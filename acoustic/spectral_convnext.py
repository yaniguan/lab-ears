"""Privacy-Preserving Multi-Resolution Spectral ConvNeXt Masked-Patch Anomaly Detector.

Implements `MultiResSpectralConvNeXtDetector` for `lab-ears` (`Layer L2`):
1. **Privacy-Preserving Multi-Resolution Log-Mel + Spectral Flux Front-End**
   (`multi_res_featurize`):
   - Computes multi-resolution Hann-windowed STFTs (`n_fft = 512, 1024, 2048`, common `hop = 512`)
     capturing both `valve` impulsive `15-30 ms` transients (`512` + positive spectral flux) and
     `fan`/`bearing` narrowband sub-255 Hz harmonic ridges (`2048`, `df = 7.8125 Hz`).
   - Strictly enforces fail-closed speech-band privacy when `drop_speech_band=True`:
     a) Pre-STFT full-clip FFT notch zeroing `[300.0, 3400.0] Hz` in `float64` prior to framing.
     b) Per-resolution STFT bin zeroing across `[300.0 - skirt_hz, 3400.0 + skirt_hz]` where
        `skirt_hz = 2 * SR / n_fft` (`62.5 Hz`, `31.25 Hz`, `15.625 Hz`).
     c) Strict filterbank exclusion so 100% of retained filter supports + Hann main-lobe skirts
        lie strictly outside `(300.0, 3400.0) Hz` (within `[[0, 255], [3464, 8000]] Hz`).
2. **Dual-Normalized 2D Depthwise-Separable ConvNeXt Masked-Patch Autoencoder + Subspace Local
   Mahalanobis kNN**:
   - Combines a per-clip temporal mean/std instance-normalized branch (invariant to stationary
     `source -> target` transfer-function shifts) and a global spectral-normalized branch.
   - Trains self-supervised frequency-time masked-patch reconstruction on normal clips only,
     scoring clips via deterministic 4-fold complementary masked-patch top-decile (`top-10%`)
     frame reconstruction error fused with PCA-subspace Ledoit-Wolf Local Mahalanobis kNN.
3. **Window-Matched Causal Streaming Conformal Calibration (`oof_chunk_conformal`)**:
   - Preserves `calibration_window_s_` / `calibration_hop_s_` (`window_s=2.0, hop_s=1.0`),
     safe `allow_pickle=False` `.npz` + `.json` bundle persistence, and `monitor_stream()`
     window-mismatch rejection.
"""

from __future__ import annotations

import hashlib
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F_nn
except ImportError:  # pragma: no cover - lightweight CPU CI without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F_nn = None  # type: ignore[assignment]

from .features import (
    HOP,
    N_FFT,
    N_MELS,
    SPEECH_BAND_HZ,
    SR,
    hz_to_mel,
    mel_to_hz,
)

MULTIRES_N_FFTS: Tuple[int, int, int] = (512, 1024, 2048)
FULLBAND_BINS_PER_BRANCH = 64
PRIVACY_LOW_BINS = 20
PRIVACY_HIGH_BINS = 28
PRIVACY_BINS_PER_BRANCH = PRIVACY_LOW_BINS + PRIVACY_HIGH_BINS  # 48 (divisible by 8)
NUM_MULTIRES_BRANCHES = 4  # 512-mel, 1024-mel, 2048-narrow+mel, positive spectral flux

FULLBAND_FEAT_DIM = NUM_MULTIRES_BRANCHES * FULLBAND_BINS_PER_BRANCH  # 256
PRIVACY_FEAT_DIM = NUM_MULTIRES_BRANCHES * PRIVACY_BINS_PER_BRANCH  # 192


def _triangular_bank_from_hz_points(
    hz_points: np.ndarray,
    fft_freqs: np.ndarray,
) -> np.ndarray:
    """Construct triangular filterbank of shape `(len(hz_points) - 2, len(fft_freqs))`."""
    n_filters = len(hz_points) - 2
    fb = np.zeros((n_filters, len(fft_freqs)), dtype=np.float32)
    for i in range(n_filters):
        lo, c, hi = float(hz_points[i]), float(hz_points[i + 1]), float(hz_points[i + 2])
        up = (fft_freqs - lo) / max(c - lo, 1e-12)
        down = (hi - fft_freqs) / max(hi - c, 1e-12)
        fb[i] = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
    return fb


def _build_branch_filterbank(
    n_fft: int,
    *,
    sr: int = SR,
    drop_speech_band: bool = True,
    narrowband_low: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build `(fb, valid_stft_bin_mask)` with strict per-resolution Hann-skirt speech exclusion."""
    fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    skirt_hz = 2.0 * float(sr) / float(n_fft)
    fmax = 0.5 * float(sr)

    if not drop_speech_band:
        valid_bins = np.ones(len(fft_freqs), dtype=bool)
        if narrowband_low:
            # 24 linear narrowband filters in [0, 600] Hz + 40 HTK mel filters in [600, 8000] Hz
            hz_lo = np.linspace(0.0, 600.0, 24 + 2)
            mels_hi = np.linspace(hz_to_mel(600.0), hz_to_mel(fmax), 40 + 2)
            hz_hi = mel_to_hz(mels_hi)
            fb = np.vstack(
                [
                    _triangular_bank_from_hz_points(hz_lo, fft_freqs),
                    _triangular_bank_from_hz_points(hz_hi, fft_freqs),
                ]
            )
        else:
            mels = np.linspace(hz_to_mel(0.0), hz_to_mel(fmax), FULLBAND_BINS_PER_BRANCH + 2)
            hz = mel_to_hz(mels)
            fb = _triangular_bank_from_hz_points(hz, fft_freqs)
        return fb.astype(np.float32), valid_bins

    # Strict Hann-skirt speech-band exclusion:
    # Retain ONLY frequencies <= (300 - skirt_hz) or >= (3400 + skirt_hz), clamped inside
    # the certified LabEarsLean outward-rounded intervals [[0, 255], [3464, 8000]] Hz!
    lo_upper = min(255.0, float(SPEECH_BAND_HZ[0]) - skirt_hz)  # 237.5 (512), 255.0 (1024, 2048)
    hi_lower = max(3464.0, float(SPEECH_BAND_HZ[1]) + skirt_hz)  # 3464.0 for all (since 3400+62.5=3462.5)

    valid_bins = (fft_freqs <= lo_upper) | (fft_freqs >= hi_lower)

    if narrowband_low:
        hz_low = np.linspace(0.0, lo_upper, PRIVACY_LOW_BINS + 2)
    else:
        mels_low = np.linspace(hz_to_mel(0.0), hz_to_mel(lo_upper), PRIVACY_LOW_BINS + 2)
        hz_low = mel_to_hz(mels_low)
        hz_low[0] = 0.0
        hz_low[-1] = lo_upper

    mels_high = np.linspace(hz_to_mel(hi_lower), hz_to_mel(fmax), PRIVACY_HIGH_BINS + 2)
    hz_high = mel_to_hz(mels_high)
    hz_high[0] = hi_lower
    hz_high[-1] = fmax

    fb_low = _triangular_bank_from_hz_points(hz_low, fft_freqs)
    fb_high = _triangular_bank_from_hz_points(hz_high, fft_freqs)
    fb = np.vstack([fb_low, fb_high])
    # Hard-zero any STFT bin inside the skirted speech band
    fb[:, ~valid_bins] = 0.0
    return fb.astype(np.float32), valid_bins


_CACHE_BANK: Dict[Tuple[int, int, bool, bool], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
_TORCH_CACHE_BANK: Dict[Tuple[int, int, bool, bool, str], Tuple[Any, Any, Any]] = {}
_TORCH_NOTCH_CACHE: Dict[Tuple[int, int, str], Any] = {}
MULTIRES_CACHE_VERSION = "multires_stft_512_1024_2048_v1"


def _get_cached_bank(
    n_fft: int,
    sr: int,
    drop_speech_band: bool,
    narrowband_low: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (int(n_fft), int(sr), bool(drop_speech_band), bool(narrowband_low))
    cached = _CACHE_BANK.get(key)
    if cached is not None:
        return cached
    fb, valid_bins = _build_branch_filterbank(
        n_fft,
        sr=sr,
        drop_speech_band=drop_speech_band,
        narrowband_low=narrowband_low,
    )
    win = np.hanning(n_fft).astype(np.float32)
    _CACHE_BANK[key] = (fb, valid_bins, win)
    return fb, valid_bins, win


def _get_cached_torch_bank(
    n_fft: int,
    sr: int,
    drop_speech_band: bool,
    narrowband_low: bool,
    device: "torch.device",
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    dev_key = str(device)
    key = (int(n_fft), int(sr), bool(drop_speech_band), bool(narrowband_low), dev_key)
    cached = _TORCH_CACHE_BANK.get(key)
    if cached is not None:
        return cached
    fb_np, valid_np, win_np = _get_cached_bank(n_fft, sr, drop_speech_band, narrowband_low)
    fb_t = torch.from_numpy(np.ascontiguousarray(fb_np.T, dtype=np.float64)).to(device)
    invalid_t = torch.from_numpy(np.ascontiguousarray(~valid_np, dtype=bool)).to(device)
    win_t = torch.from_numpy(np.ascontiguousarray(win_np, dtype=np.float64)).to(device)
    _TORCH_CACHE_BANK[key] = (fb_t, invalid_t, win_t)
    return fb_t, invalid_t, win_t


def _get_cached_torch_notch_mask(
    n_samples: int,
    sr: int,
    device: "torch.device",
) -> "torch.Tensor":
    key = (int(n_samples), int(sr), str(device))
    cached = _TORCH_NOTCH_CACHE.get(key)
    if cached is not None:
        return cached
    clip_freqs = torch.fft.rfftfreq(int(n_samples), d=1.0 / float(sr), device=device, dtype=torch.float64)
    notch = (clip_freqs >= SPEECH_BAND_HZ[0]) & (clip_freqs <= SPEECH_BAND_HZ[1])
    _TORCH_NOTCH_CACHE[key] = notch
    return notch


def multi_res_featurize(
    x: np.ndarray,
    drop_speech_band: bool = True,
    *,
    sr: int = SR,
    pad_end: bool = True,
) -> np.ndarray:
    """Compute privacy-preserving multi-resolution `(512, 1024, 2048)` log-mel + spectral flux.

    Returns:
        2D `float32` array of shape `(n_frames, 192)` when `drop_speech_band=True`
        or `(n_frames, 256)` when `drop_speech_band=False`.
    """
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D mono waveform, got shape {arr.shape}")
    if arr.size == 0:
        raise ValueError("Cannot compute multi_res_featurize on empty waveform")
    if not np.isfinite(arr).all():
        raise ValueError("Waveform contains NaN or Inf")

    if drop_speech_band:
        # Stage 1: Exact pre-STFT full-clip spectral notch removing [300.0, 3400.0] Hz in float64
        clip_spec = np.fft.rfft(arr.astype(np.float64, copy=False))
        clip_freqs = np.fft.rfftfreq(arr.size, d=1.0 / float(sr))
        clip_spec[(clip_freqs >= SPEECH_BAND_HZ[0]) & (clip_freqs <= SPEECH_BAND_HZ[1])] = 0.0
        arr = np.fft.irfft(clip_spec, n=arr.size).astype(np.float32)

    if len(arr) < N_FFT:
        x_base = np.pad(arr, (0, N_FFT - len(arr)))
    elif pad_end:
        rem = (len(arr) - N_FFT) % HOP
        x_base = np.pad(arr, (0, HOP - rem)) if rem != 0 else arr
    else:
        x_base = arr

    n_frames = (len(x_base) - N_FFT) // HOP + 1

    # 1) 1024-pt Hann STFT (balanced mid-scale)
    fb_1024, valid_1024, win_1024 = _get_cached_bank(1024, sr, drop_speech_band, False)
    frames_1024 = sliding_window_view(x_base, 1024)[::HOP]
    spec_1024 = np.abs(np.fft.rfft(frames_1024 * win_1024, axis=1)) ** 2
    if drop_speech_band:
        spec_1024[:, ~valid_1024] = 0.0
    mel_1024 = 10.0 * np.log10(spec_1024 @ fb_1024.T + 1e-10)

    # 2) 512-pt Hann STFT with peak over two 256-hop sub-windows per 512-hop frame (valve transients)
    fb_512, valid_512, win_512 = _get_cached_bank(512, sr, drop_speech_band, False)
    sub_512_a = sliding_window_view(x_base, 512)[0 : n_frames * HOP : HOP]
    sub_512_b = sliding_window_view(x_base, 512)[256 : 256 + n_frames * HOP : HOP]
    spec_512_a = np.abs(np.fft.rfft(sub_512_a * win_512, axis=1)) ** 2
    spec_512_b = np.abs(np.fft.rfft(sub_512_b * win_512, axis=1)) ** 2
    spec_512 = np.maximum(spec_512_a, spec_512_b)
    if drop_speech_band:
        spec_512[:, ~valid_512] = 0.0
    mel_512 = 10.0 * np.log10(spec_512 @ fb_512.T + 1e-10)

    # 3) 2048-pt Hann STFT with narrowband sub-255 Hz bank (fan blade-pass harmonics)
    fb_2048, valid_2048, win_2048 = _get_cached_bank(2048, sr, drop_speech_band, True)
    x_pad_2048 = np.pad(x_base, (512, 512), mode="constant")
    frames_2048 = sliding_window_view(x_pad_2048, 2048)[::HOP][:n_frames]
    spec_2048 = np.abs(np.fft.rfft(frames_2048 * win_2048, axis=1)) ** 2
    if drop_speech_band:
        spec_2048[:, ~valid_2048] = 0.0
    mel_2048 = 10.0 * np.log10(spec_2048 @ fb_2048.T + 1e-10)

    # 4) Positive half-wave rectified spectral flux on fine 512-pt scale
    flux_512 = np.zeros_like(mel_512, dtype=np.float32)
    if n_frames > 1:
        flux_512[1:] = np.maximum(0.0, mel_512[1:] - mel_512[:-1])

    stacked = np.concatenate([mel_512, mel_1024, mel_2048, flux_512], axis=1)
    return np.ascontiguousarray(stacked, dtype=np.float32)


def _batched_stft_group(
    x_group: "torch.Tensor",
    *,
    drop_speech_band: bool,
    sr: int,
    pad_end: bool,
    dev: "torch.device",
) -> "torch.Tensor":
    """Vectorized multi-resolution STFT + Hann-skirt speech excision on uniform-length `(B, N)`."""
    B_g, N = int(x_group.shape[0]), int(x_group.shape[1])
    x_cur = x_group.to(device=dev, dtype=torch.float32)

    if drop_speech_band:
        # Stage 1: Exact vectorized pre-STFT full-clip spectral notch [300.0, 3400.0] Hz in float64
        clip_spec = torch.fft.rfft(x_cur.to(torch.float64), dim=1)
        notch_mask = _get_cached_torch_notch_mask(N, sr, dev)
        clip_spec = clip_spec.masked_fill(notch_mask.unsqueeze(0), 0.0)
        x_cur = torch.fft.irfft(clip_spec, n=N, dim=1).to(torch.float32)

    if N < N_FFT:
        pad_r = N_FFT - N
    elif pad_end:
        rem = (N - N_FFT) % HOP
        pad_r = (HOP - rem) if rem != 0 else 0
    else:
        pad_r = 0

    x_base = (
        F_nn.pad(x_cur, (0, pad_r), mode="constant", value=0.0).to(torch.float64)
        if pad_r > 0
        else x_cur.to(torch.float64)
    )
    L_base = int(x_base.shape[1])
    n_frames = (L_base - N_FFT) // HOP + 1
    len_1024 = (n_frames - 1) * HOP + 1024
    x_1024 = x_base[:, :len_1024]

    # 1) 1024-pt Hann STFT: (B_g, 513, n_frames) -> (B_g, n_frames, 513)
    fb_1024_t, inv_1024, win_1024 = _get_cached_torch_bank(1024, sr, drop_speech_band, False, dev)
    stft_1024 = torch.stft(
        x_1024,
        n_fft=1024,
        hop_length=HOP,
        win_length=1024,
        window=win_1024,
        center=False,
        return_complex=True,
    )
    spec_1024 = (stft_1024.real.square() + stft_1024.imag.square()).transpose(1, 2)
    if drop_speech_band:
        spec_1024 = spec_1024.masked_fill(inv_1024.view(1, 1, -1), 0.0)
    mel_1024 = 10.0 * torch.log10(torch.matmul(spec_1024, fb_1024_t) + 1e-10)

    # 2) 512-pt Hann STFT with peak over two 256-hop sub-windows per 512-hop frame
    fb_512_t, inv_512, win_512 = _get_cached_torch_bank(512, sr, drop_speech_band, False, dev)
    len_512 = n_frames * HOP + 256
    x_512 = x_base[:, :len_512]
    stft_512 = torch.stft(
        x_512,
        n_fft=512,
        hop_length=256,
        win_length=512,
        window=win_512,
        center=False,
        return_complex=True,
    )  # (B_g, 257, 2 * n_frames)
    pow_512 = (stft_512.real.square() + stft_512.imag.square()).view(B_g, 257, n_frames, 2)
    spec_512 = pow_512.max(dim=3).values.transpose(1, 2)
    if drop_speech_band:
        spec_512 = spec_512.masked_fill(inv_512.view(1, 1, -1), 0.0)
    mel_512 = 10.0 * torch.log10(torch.matmul(spec_512, fb_512_t) + 1e-10)

    # 3) 2048-pt Hann STFT with (512, 512) zero-padding and narrowband sub-255 Hz bank
    fb_2048_t, inv_2048, win_2048 = _get_cached_torch_bank(2048, sr, drop_speech_band, True, dev)
    x_pad_2048 = F_nn.pad(x_base, (512, 512), mode="constant", value=0.0)
    len_2048 = (n_frames - 1) * HOP + 2048
    stft_2048 = torch.stft(
        x_pad_2048[:, :len_2048],
        n_fft=2048,
        hop_length=HOP,
        win_length=2048,
        window=win_2048,
        center=False,
        return_complex=True,
    )
    spec_2048 = (stft_2048.real.square() + stft_2048.imag.square()).transpose(1, 2)
    if drop_speech_band:
        spec_2048 = spec_2048.masked_fill(inv_2048.view(1, 1, -1), 0.0)
    mel_2048 = 10.0 * torch.log10(torch.matmul(spec_2048, fb_2048_t) + 1e-10)

    # 4) Positive half-wave rectified spectral flux on fine 512-pt scale in float64 before float32 cast
    flux_512 = torch.zeros_like(mel_512)
    if n_frames > 1:
        flux_512[:, 1:, :] = torch.clamp_min(mel_512[:, 1:, :] - mel_512[:, :-1, :], 0.0)

    return torch.cat([mel_512, mel_1024, mel_2048, flux_512], dim=2).to(torch.float32).contiguous()


def batched_multi_res_featurize(
    wavs: Sequence[Any] | np.ndarray | "torch.Tensor",
    drop_speech_band: bool = True,
    *,
    sr: int = SR,
    pad_end: bool = True,
    batch_size: int = 128,
    device: Optional[str] = None,
    return_tensors: bool = False,
) -> List[Any]:
    """Batched PyTorch `torch.stft` multi-resolution (`512, 1024, 2048`) front-end.

    Vectorizes the `float64` pre-STFT `[300, 3400] Hz` notch, all three Hann-windowed STFTs,
    per-resolution Hann-skirt speech-band bin zeroing, mel-filterbank matrix multiplications,
    and positive spectral flux across `batch_size` clips simultaneously on CUDA cuFFT or
    multi-core CPU SIMD, preserving `< 1e-4` numerical parity and speech-band invariance with
    single-clip `multi_res_featurize`.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    if isinstance(wavs, np.ndarray):
        if wavs.ndim != 2:
            raise ValueError(f"Expected 2D (B, N) waveform batch array, got shape {wavs.shape}")
        wav_items: List[Any] = [wavs[i] for i in range(wavs.shape[0])]
    elif torch is not None and isinstance(wavs, torch.Tensor):
        if wavs.ndim != 2:
            raise ValueError(f"Expected 2D (B, N) waveform batch tensor, got shape {tuple(wavs.shape)}")
        wav_items = [wavs[i] for i in range(wavs.shape[0])]
    else:
        wav_items = list(wavs)

    if not wav_items:
        return []

    if torch is None:
        return [
            multi_res_featurize(np.asarray(w, dtype=np.float32), drop_speech_band, sr=sr, pad_end=pad_end)
            for w in wav_items
        ]

    eff_dev_str = device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(eff_dev_str)

    # Validate waveforms and group by exact sample length so pre-STFT FFT notch has zero length distortion
    by_length: Dict[int, List[Tuple[int, "torch.Tensor"]]] = {}
    for idx, w in enumerate(wav_items):
        if isinstance(w, torch.Tensor):
            t_w = w.detach().to(dtype=torch.float32)
            if t_w.ndim != 1:
                raise ValueError(f"Expected 1D mono waveform at index {idx}, got shape {tuple(t_w.shape)}")
            if t_w.numel() == 0:
                raise ValueError(f"Cannot compute batched_multi_res_featurize on empty waveform at index {idx}")
            if not bool(torch.isfinite(t_w).all()):
                raise ValueError(f"Waveform at index {idx} contains NaN or Inf")
        else:
            arr = np.asarray(w, dtype=np.float32)
            if arr.ndim != 1:
                raise ValueError(f"Expected 1D mono waveform at index {idx}, got shape {arr.shape}")
            if arr.size == 0:
                raise ValueError(f"Cannot compute batched_multi_res_featurize on empty waveform at index {idx}")
            if not np.isfinite(arr).all():
                raise ValueError(f"Waveform at index {idx} contains NaN or Inf")
            t_w = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        by_length.setdefault(int(t_w.numel()), []).append((idx, t_w))

    results: List[Any] = [None] * len(wav_items)
    with torch.inference_mode():
        for _, group in by_length.items():
            for s_i in range(0, len(group), batch_size):
                sub = group[s_i : s_i + batch_size]
                x_batch = torch.stack([item[1] for item in sub], dim=0)
                feats_b = _batched_stft_group(
                    x_batch,
                    drop_speech_band=drop_speech_band,
                    sr=sr,
                    pad_end=pad_end,
                    dev=dev,
                )
                if return_tensors:
                    for local_i, (orig_idx, _) in enumerate(sub):
                        results[orig_idx] = feats_b[local_i].clone()
                else:
                    feats_np = feats_b.cpu().numpy()
                    for local_i, (orig_idx, _) in enumerate(sub):
                        results[orig_idx] = np.ascontiguousarray(feats_np[local_i], dtype=np.float32)
    return results


def _waveform_digest_list(wavs: Sequence[np.ndarray], paths: Optional[Sequence[Path]] = None) -> str:
    """Compute fast deterministic SHA-256 content digest across clip metadata and head/tail samples."""
    h = hashlib.sha256()
    h.update(f"n={len(wavs)}|".encode("utf-8"))
    for idx, w in enumerate(wavs):
        arr = np.asarray(w, dtype=np.float32)
        name = paths[idx].name if paths is not None and idx < len(paths) else f"clip_{idx}"
        h.update(f"{name}:{arr.shape[0]}:".encode("utf-8"))
        if arr.size <= 512:
            h.update(arr.tobytes())
        else:
            h.update(arr[:256].tobytes())
            h.update(arr[arr.size // 2 : arr.size // 2 + 128].tobytes())
            h.update(arr[-256:].tobytes())
    return h.hexdigest()[:24]


def save_multires_feature_cache(cache_path: Path | str, features: Sequence[np.ndarray]) -> Path:
    """Persist variable-length 2D feature matrices via `allow_pickle=False` `.npz` (or `.pt`)."""
    p = Path(cache_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    feat_list = [np.ascontiguousarray(f, dtype=np.float32) for f in features]
    offsets = np.zeros(len(feat_list) + 1, dtype=np.int64)
    for idx, f in enumerate(feat_list):
        offsets[idx + 1] = offsets[idx] + int(f.shape[0])
    flat = (
        np.concatenate(feat_list, axis=0)
        if feat_list
        else np.zeros((0, PRIVACY_FEAT_DIM), dtype=np.float32)
    )
    tmp_p = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    if p.suffix == ".pt":
        if torch is None:
            raise ImportError("PyTorch is required to save .pt feature caches")
        torch.save({"flat": torch.from_numpy(flat), "offsets": torch.from_numpy(offsets)}, tmp_p)
        os.replace(tmp_p, p)
        return p
    with open(tmp_p, "wb") as fh:
        np.savez(fh, flat=flat, offsets=offsets)
    os.replace(tmp_p, p)
    return p


def load_multires_feature_cache(cache_path: Path | str) -> List[np.ndarray]:
    """Load cached 2D feature matrices saved by `save_multires_feature_cache` (`allow_pickle=False`)."""
    p = Path(cache_path)
    if p.suffix == ".pt":
        if torch is None:
            raise ImportError("PyTorch is required to load .pt feature caches")
        payload = torch.load(p, map_location="cpu", weights_only=True)
        flat = payload["flat"].numpy().astype(np.float32, copy=False)
        offsets = payload["offsets"].numpy().astype(np.int64, copy=False)
    else:
        with np.load(p, allow_pickle=False) as arc:
            flat = np.asarray(arc["flat"], dtype=np.float32)
            offsets = np.asarray(arc["offsets"], dtype=np.int64)
    return [
        np.ascontiguousarray(flat[int(offsets[i]) : int(offsets[i + 1])], dtype=np.float32)
        for i in range(len(offsets) - 1)
    ]


def load_or_compute_multires_features(
    wavs: Sequence[np.ndarray],
    *,
    drop_speech_band: bool = True,
    sr: int = SR,
    pad_end: bool = True,
    batch_size: int = 128,
    device: Optional[str] = None,
    cache_dir: Optional[Path | str] = None,
    cache_tag: str = "clips",
    paths: Optional[Sequence[Path]] = None,
    cache_ext: str = ".npz",
) -> Tuple[List[np.ndarray], bool, float]:
    """Load cached multi-resolution features from disk or compute once via `batched_multi_res_featurize`.

    Returns:
        `(features_list, cache_hit, elapsed_seconds)`
    """
    t0 = time.perf_counter()
    if cache_dir is None:
        feats = batched_multi_res_featurize(
            wavs,
            drop_speech_band=drop_speech_band,
            sr=sr,
            pad_end=pad_end,
            batch_size=batch_size,
            device=device,
        )
        return feats, False, time.perf_counter() - t0

    ext = cache_ext if cache_ext.startswith(".") else f".{cache_ext}"
    digest = _waveform_digest_list(wavs, paths=paths)
    fname = (
        f"{MULTIRES_CACHE_VERSION}_{cache_tag}_sr{sr}_drop{int(bool(drop_speech_band))}"
        f"_pad{int(bool(pad_end))}_{digest}{ext}"
    )
    c_path = Path(cache_dir) / fname
    if c_path.is_file():
        try:
            feats = load_multires_feature_cache(c_path)
            if len(feats) == len(wavs):
                return feats, True, time.perf_counter() - t0
        except Exception:
            pass

    feats = batched_multi_res_featurize(
        wavs,
        drop_speech_band=drop_speech_band,
        sr=sr,
        pad_end=pad_end,
        batch_size=batch_size,
        device=device,
    )
    save_multires_feature_cache(c_path, feats)
    return feats, False, time.perf_counter() - t0


def benchmark_multires_featurize_throughput(
    wavs: Sequence[np.ndarray],
    *,
    drop_speech_band: bool = True,
    batch_size: int = 128,
    device: Optional[str] = None,
    cache_dir: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Benchmark clips/sec speedup and numerical parity of `batched_multi_res_featurize` vs sequential."""
    if not wavs:
        raise ValueError("wavs must contain at least 1 waveform to benchmark")

    # Warm up filterbanks and FFT plans
    _ = multi_res_featurize(wavs[0], drop_speech_band=drop_speech_band)
    _ = batched_multi_res_featurize(
        wavs[: min(4, len(wavs))],
        drop_speech_band=drop_speech_band,
        batch_size=batch_size,
        device=device,
    )
    if torch is not None and (device or "").startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()

    t_seq0 = time.perf_counter()
    ref_feats = [multi_res_featurize(w, drop_speech_band=drop_speech_band) for w in wavs]
    seq_s = max(1e-9, time.perf_counter() - t_seq0)

    t_bat0 = time.perf_counter()
    bat_feats = batched_multi_res_featurize(
        wavs,
        drop_speech_band=drop_speech_band,
        batch_size=batch_size,
        device=device,
    )
    if torch is not None and (device or "").startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    bat_s = max(1e-9, time.perf_counter() - t_bat0)

    max_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(ref_feats, bat_feats))
    n_clips = len(wavs)
    seq_cps = n_clips / seq_s
    bat_cps = n_clips / bat_s

    out: Dict[str, Any] = {
        "n_clips": n_clips,
        "drop_speech_band": bool(drop_speech_band),
        "device": device if device is not None else ("cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"),
        "sequential_s": round(seq_s, 4),
        "batched_torch_stft_s": round(bat_s, 4),
        "sequential_clips_per_s": round(seq_cps, 2),
        "batched_torch_stft_clips_per_s": round(bat_cps, 2),
        "speedup_batched_vs_sequential_x": round(bat_cps / max(seq_cps, 1e-9), 2),
        "max_abs_diff_vs_reference": float(f"{max_diff:.3e}"),
    }

    if cache_dir is not None:
        _, _, _ = load_or_compute_multires_features(
            wavs,
            drop_speech_band=drop_speech_band,
            batch_size=batch_size,
            device=device,
            cache_dir=cache_dir,
            cache_tag="bench",
        )
        _, hit, hit_s = load_or_compute_multires_features(
            wavs,
            drop_speech_band=drop_speech_band,
            batch_size=batch_size,
            device=device,
            cache_dir=cache_dir,
            cache_tag="bench",
        )
        cache_cps = n_clips / max(1e-9, hit_s)
        out["disk_cache_hit"] = bool(hit)
        out["disk_cache_s"] = round(hit_s, 4)
        out["disk_cache_clips_per_s"] = round(cache_cps, 2)
        out["speedup_disk_cache_vs_sequential_x"] = round(cache_cps / max(seq_cps, 1e-9), 2)
    return out


def _unpack_to_4channel(arr: np.ndarray) -> np.ndarray:
    """Convert 2D `(T, D)` feature matrix (multi-res `192`/`256` or 1-scale `log_mel`) to `(4, F, T)`."""
    x = np.asarray(arr, dtype=np.float32)
    T, D = x.shape
    if D in (PRIVACY_FEAT_DIM, FULLBAND_FEAT_DIM) and D % NUM_MULTIRES_BRANCHES == 0:
        F_bins = D // NUM_MULTIRES_BRANCHES
        # (T, 4, F) -> (4, F, T)
        return np.transpose(x.reshape(T, NUM_MULTIRES_BRANCHES, F_bins), (1, 2, 0)).copy()

    # Fallback when fitted directly on single-resolution 2D log_mel (T, F_mel):
    # Synthesize 4 temporal-spectral views padded to a multiple of 8 frequency bins
    F_pad = int(math.ceil(D / 8.0) * 8)
    mel_p = np.pad(x, ((0, 0), (0, F_pad - D)), mode="edge") if F_pad > D else x
    smooth2 = mel_p.copy()
    if T > 1:
        smooth2[1:] = 0.5 * (mel_p[1:] + mel_p[:-1])
    smooth4 = smooth2.copy()
    if T > 2:
        smooth4[2:] = 0.5 * (smooth2[2:] + smooth2[:-2])
    flux = np.zeros_like(mel_p)
    if T > 1:
        flux[1:] = np.maximum(0.0, mel_p[1:] - mel_p[:-1])
    ch4 = np.stack([mel_p.T, smooth2.T, smooth4.T, flux.T], axis=0)
    return np.ascontiguousarray(ch4, dtype=np.float32)


def _slice_temporal_patches_4ch(
    ch4: np.ndarray,
    window_frames: int = 64,
    hop_frames: int = 32,
) -> List[Tuple[np.ndarray, int]]:
    """Slice `(4, F, T)` into `(4, F, T_pad)` patches (padded to multiple of 8, >= 16) + valid `T_orig`."""
    T = int(ch4.shape[2])
    if T <= window_frames:
        raw_wins = [ch4]
    else:
        starts = list(range(0, T - window_frames + 1, hop_frames))
        if starts[-1] != T - window_frames:
            starts.append(T - window_frames)
        raw_wins = [ch4[:, :, s : s + window_frames] for s in starts]

    out: List[Tuple[np.ndarray, int]] = []
    for w in raw_wins:
        t_len = int(w.shape[2])
        t_pad = max(16, int(math.ceil(t_len / 8.0) * 8))
        if t_pad > t_len:
            w_p = np.pad(w, ((0, 0), (0, 0), (0, t_pad - t_len)), mode="edge")
        else:
            w_p = w
        out.append((np.ascontiguousarray(w_p, dtype=np.float32), t_len))
    return out


def _multiscale_statistical_summary(ch4: np.ndarray) -> np.ndarray:
    """Extract deterministic spectral-temporal summary `[mean, std, p90, crest]` from `(4, F, T)`."""
    # Shape (4, F, T) -> flatten (4*F, T)
    flat = ch4.reshape(-1, ch4.shape[2])
    mu = flat.mean(axis=1)
    sd = flat.std(axis=1)
    p50 = np.percentile(flat, 50, axis=1).astype(np.float32)
    p95 = np.percentile(flat, 95, axis=1).astype(np.float32)
    crest = p95 - p50
    return np.concatenate([mu, sd, p95, crest]).astype(np.float32)


if torch is not None:

    class _ChannelLayerNorm2d(nn.Module):
        """Channel-wise LayerNorm over `(B, C, F, T)` matching ConvNeXt 2D normalization."""

        def __init__(self, channels: int, eps: float = 1e-6) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(channels))
            self.bias = nn.Parameter(torch.zeros(channels))
            self.eps = float(eps)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x_nhwc = x.permute(0, 2, 3, 1)
            normed = F_nn.layer_norm(x_nhwc, (x_nhwc.shape[-1],), self.weight, self.bias, self.eps)
            return normed.permute(0, 3, 1, 2)


    class _SpectralConvNeXtBlock2d(nn.Module):
        """2D Depthwise-Separable Spectral-Temporal ConvNeXt block with fused NHWC MLP."""

        def __init__(
            self,
            dim: int,
            *,
            kernel_size: Tuple[int, int] = (5, 5),
            mlp_ratio: int = 3,
            layer_scale_init: float = 1e-2,
        ) -> None:
            super().__init__()
            pad = (kernel_size[0] // 2, kernel_size[1] // 2)
            self.dwconv = nn.Conv2d(dim, dim, kernel_size=kernel_size, padding=pad, groups=dim)
            self.norm = _ChannelLayerNorm2d(dim)
            hidden_dim = int(dim * mlp_ratio)
            self.pwconv1 = nn.Conv2d(dim, hidden_dim, kernel_size=1)
            self.act = nn.GELU()
            self.pwconv2 = nn.Conv2d(hidden_dim, dim, kernel_size=1)
            self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            residual = x
            h = self.dwconv(x).permute(0, 2, 3, 1)
            h = F_nn.layer_norm(h, (h.shape[-1],), self.norm.weight, self.norm.bias, self.norm.eps)
            h = F_nn.linear(h, self.pwconv1.weight.squeeze(-1).squeeze(-1), self.pwconv1.bias)
            h = F_nn.gelu(h)
            h = F_nn.linear(h, self.pwconv2.weight.squeeze(-1).squeeze(-1), self.pwconv2.bias)
            return residual + (h * self.gamma).permute(0, 3, 1, 2)


    class SpectralConvNeXtAutoencoder(nn.Module):
        """Dual-branch 2D Depthwise-Separable ConvNeXt Masked-Patch Autoencoder."""

        def __init__(
            self,
            in_channels: int = 8,
            dims: Tuple[int, int, int] = (32, 64, 96),
            patch_size: Tuple[int, int] = (8, 8),
        ) -> None:
            super().__init__()
            c0, c1, c2 = int(dims[0]), int(dims[1]), int(dims[2])
            self.in_channels = int(in_channels)
            self.dims = (c0, c1, c2)
            self.patch_size = (int(patch_size[0]), int(patch_size[1]))

            self.mask_token = nn.Parameter(torch.zeros(1, in_channels, 1, 1))

            self.stem = nn.Sequential(
                nn.Conv2d(in_channels, c0, kernel_size=2, stride=2),
                _ChannelLayerNorm2d(c0),
            )
            self.enc1 = nn.Sequential(
                _SpectralConvNeXtBlock2d(c0, kernel_size=(5, 5)),
                _SpectralConvNeXtBlock2d(c0, kernel_size=(5, 5)),
            )
            self.down1 = nn.Sequential(
                _ChannelLayerNorm2d(c0),
                nn.Conv2d(c0, c1, kernel_size=2, stride=2),
            )
            self.enc2 = nn.Sequential(
                _SpectralConvNeXtBlock2d(c1, kernel_size=(5, 5)),
                _SpectralConvNeXtBlock2d(c1, kernel_size=(5, 5)),
            )
            self.down2 = nn.Sequential(
                _ChannelLayerNorm2d(c1),
                nn.Conv2d(c1, c2, kernel_size=2, stride=2),
            )
            self.bottleneck = nn.Sequential(
                _SpectralConvNeXtBlock2d(c2, kernel_size=(3, 3)),
                _SpectralConvNeXtBlock2d(c2, kernel_size=(3, 3)),
            )

            self.up2 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
            self.dec2 = _SpectralConvNeXtBlock2d(c1, kernel_size=(5, 5))
            self.up1 = nn.ConvTranspose2d(c1, c0, kernel_size=2, stride=2)
            self.dec1 = _SpectralConvNeXtBlock2d(c0, kernel_size=(5, 5))
            self.head = nn.ConvTranspose2d(c0, in_channels, kernel_size=2, stride=2)

        def encode_latent(self, x_dual: "torch.Tensor") -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            h0 = self.enc1(self.stem(x_dual))
            h1 = self.enc2(self.down1(h0))
            z = self.bottleneck(self.down2(h1))
            return h0, h1, z

        def decode_from_latent(
            self,
            z: "torch.Tensor",
            target_hw: Tuple[int, int],
        ) -> "torch.Tensor":
            u1 = self.dec2(self.up2(z))
            u0 = self.dec1(self.up1(u1))
            out = self.head(u0)
            if out.shape[-2:] != target_hw:
                out = F_nn.interpolate(out, size=target_hw, mode="bilinear", align_corners=False)
            return out

        def forward(
            self,
            x_dual: "torch.Tensor",
            patch_mask: Optional["torch.Tensor"] = None,
        ) -> Tuple["torch.Tensor", "torch.Tensor"]:
            """Forward pass with optional binary `(B, 1, F, T)` `patch_mask` (1.0 = masked)."""
            if patch_mask is not None:
                x_in = x_dual * (1.0 - patch_mask) + self.mask_token * patch_mask
            else:
                x_in = x_dual
            _, _, z = self.encode_latent(x_in)
            recon = self.decode_from_latent(z, (x_dual.shape[2], x_dual.shape[3]))
            return recon, z


class MultiResSpectralConvNeXtDetector:
    """Unsupervised Multi-Resolution ConvNeXt Masked-Patch + Subspace Local Mahalanobis kNN Detector."""

    name = "spectral_convnext"
    is_neural_detector = True

    def __init__(
        self,
        *,
        dims: Tuple[int, int, int] = (32, 64, 96),
        epochs: int = 25,
        batch_size: int = 64,
        lr: float = 1.5e-3,
        mask_ratio: float = 0.35,
        subspace_dim: int = 96,
        knn_k: int = 3,
        w_knn: float = 0.30,
        w_recon: float = 0.55,
        w_maha: float = 0.15,
        pooling: str = "mean",
        window_frames: int = 64,
        hop_frames: int = 32,
        max_patches: int = 6000,
        seed: int = 0,
        device: Optional[str] = None,
        compile_model: bool = False,
    ) -> None:
        if pooling not in ("mean", "p95", "max_window"):
            raise ValueError(f"Unsupported pooling={pooling!r}")
        if window_frames < 1 or hop_frames < 1 or knn_k < 1 or epochs < 1:
            raise ValueError("Invalid hyperparameters for MultiResSpectralConvNeXtDetector")

        self.dims = (int(dims[0]), int(dims[1]), int(dims[2]))
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.lr = float(lr)
        self.mask_ratio = float(mask_ratio)
        self.subspace_dim = int(subspace_dim)
        self.knn_k = int(knn_k)
        self.w_knn = float(w_knn)
        self.w_recon = float(w_recon)
        self.w_maha = float(w_maha)
        self.pooling = str(pooling)
        self.window_frames = int(window_frames)
        self.hop_frames = int(hop_frames)
        self.max_patches = int(max_patches)
        self.seed = int(seed)
        self.compile_model = bool(compile_model)

        if device is None:
            self.device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        else:
            self.device = str(device)

        self.n_mels_: Optional[int] = None
        self.freq_bins_: Optional[int] = None
        self.speech_band_dropped_: Optional[bool] = None
        self._uses_multires_frontend_: bool = False

        self.global_mu_: Optional[np.ndarray] = None  # (4, F, 1)
        self.global_sd_: Optional[np.ndarray] = None  # (4, F, 1)
        self.net_: Optional["SpectralConvNeXtAutoencoder"] = None

        self.desc_mu_: Optional[np.ndarray] = None
        self.desc_sd_: Optional[np.ndarray] = None
        self.pca_components_: Optional[np.ndarray] = None
        self.pca_mean_: Optional[np.ndarray] = None
        self.lw_location_: Optional[np.ndarray] = None
        self.lw_precision_: Optional[np.ndarray] = None
        self.whitening_mat_: Optional[np.ndarray] = None
        self.whitened_bank_: Optional[np.ndarray] = None
        self.effective_k_: Optional[int] = None
        self._nn_: Optional[NearestNeighbors] = None

        # Normal-only robust fusion calibration (median, scale) for [s_knn, s_recon, s_maha]
        self.comp_medians_: Optional[np.ndarray] = None
        self.comp_scales_: Optional[np.ndarray] = None

        self.calibration_window_s_: Optional[float] = None
        self.calibration_hop_s_: Optional[float] = None
        self._loaded_from_bundle_: bool = False
        self._train_fingerprints_: set = set()

    def _clone_unfit(self) -> "MultiResSpectralConvNeXtDetector":
        return MultiResSpectralConvNeXtDetector(
            dims=self.dims,
            epochs=self.epochs,
            batch_size=self.batch_size,
            lr=self.lr,
            mask_ratio=self.mask_ratio,
            subspace_dim=self.subspace_dim,
            knn_k=self.knn_k,
            w_knn=self.w_knn,
            w_recon=self.w_recon,
            w_maha=self.w_maha,
            pooling=self.pooling,
            window_frames=self.window_frames,
            hop_frames=self.hop_frames,
            max_patches=self.max_patches,
            seed=self.seed,
            device=self.device,
            compile_model=self.compile_model,
        )

    def featurize_waveform(self, wav: np.ndarray, *, drop_speech_band: bool = True) -> np.ndarray:
        """Featurize a raw 1D waveform matching the detector's fitted frontend layout."""
        if self.n_mels_ is not None and not self._uses_multires_frontend_:
            from .features import log_mel

            return log_mel(wav, drop_speech_band=drop_speech_band)
        return multi_res_featurize(wav, drop_speech_band=drop_speech_band)

    @staticmethod
    def _infer_drop_speech(feat_dim: int) -> Optional[bool]:
        if feat_dim in (FULLBAND_FEAT_DIM, N_MELS):
            return False
        if feat_dim == PRIVACY_FEAT_DIM:
            return True
        from .features import speech_band_mask

        if feat_dim == int(speech_band_mask().sum()):
            return True
        return None

    @staticmethod
    def _fingerprint(arr: np.ndarray) -> Tuple[int, int, float, float, float, float]:
        a = np.asarray(arr, dtype=np.float32)
        return (
            int(a.shape[0]),
            int(a.shape[1]),
            round(float(a[0, 0]), 5),
            round(float(a[-1, -1]), 5),
            round(float(a.mean()), 5),
            round(float(a.std()), 5),
        )

    def _dual_normalize_batch(self, x_4ch: np.ndarray) -> np.ndarray:
        """Construct `(N, 8, F, T)` = `[per-clip temporal instance norm, global spectral norm]`."""
        assert self.global_mu_ is not None and self.global_sd_ is not None
        inst_mu = x_4ch.mean(axis=3, keepdims=True)
        inst_sd = x_4ch.std(axis=3, keepdims=True) + 0.10
        x_inst = (x_4ch - inst_mu) / inst_sd
        x_glob = (x_4ch - self.global_mu_[None, :, :, :]) / self.global_sd_[None, :, :, :]
        return np.concatenate([x_inst, x_glob], axis=1).astype(np.float32, copy=False)

    def _make_complementary_patch_masks(
        self,
        F_bins: int,
        T_pad: int,
        device: str,
    ) -> "torch.Tensor":
        """Build 2 disjoint 50% checkerboard `(2, 1, F, T_pad)` patch masks covering 100% of `(F, T_pad)`."""
        pf, pt = 8, 8
        nf = max(1, F_bins // pf)
        nt = max(1, T_pad // pt)
        grid_f = torch.arange(nf, device=device).view(nf, 1)
        grid_t = torch.arange(nt, device=device).view(1, nt)
        mod2 = (grid_f + grid_t) % 2  # (nf, nt) in {0, 1}
        masks = []
        for k in range(2):
            m_grid = (mod2 == k).float().unsqueeze(0).unsqueeze(0)  # (1, 1, nf, nt)
            m_full = F_nn.interpolate(m_grid, size=(F_bins, T_pad), mode="nearest")
            masks.append(m_full)
        return torch.cat(masks, dim=0)  # (2, 1, F, T_pad)

    @torch.inference_mode() if torch is not None else (lambda fn: fn)  # type: ignore[misc]
    def _encode_and_recon_patches(
        self,
        patches_with_len: Sequence[Tuple[np.ndarray, int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(hybrid_recon_errors[N], descriptors[N, D_desc])` for `N` patches."""
        if torch is None or self.net_ is None:
            raise RuntimeError("PyTorch SpectralConvNeXtAutoencoder is not initialized")
        self.net_.eval()
        eval_net = getattr(self, "_compiled_net_", None) or self.net_

        # Group patches by padded temporal length T_pad (almost all have T_pad == 64)
        N = len(patches_with_len)
        recon_scores = np.zeros(N, dtype=np.float64)
        descriptors: List[Optional[np.ndarray]] = [None] * N
        eval_bs = max(self.batch_size, 128)
        q_pair = torch.tensor([0.50, 0.95], device=self.device, dtype=torch.float32)

        by_tpad: Dict[int, List[int]] = {}
        for idx, (w_p, _) in enumerate(patches_with_len):
            by_tpad.setdefault(int(w_p.shape[2]), []).append(idx)

        for t_pad, idxs in by_tpad.items():
            F_bins = int(patches_with_len[idxs[0]][0].shape[1])
            comp_masks = self._make_complementary_patch_masks(F_bins, t_pad, self.device)  # (2, 1, F, T)
            n_folds = int(comp_masks.shape[0])

            for start_i in range(0, len(idxs), eval_bs):
                sub_idxs = idxs[start_i : start_i + eval_bs]
                B = len(sub_idxs)
                raw_batch = np.stack([patches_with_len[i][0] for i in sub_idxs], axis=0)  # (B, 4, F, T)
                dual_batch = self._dual_normalize_batch(raw_batch)  # (B, 8, F, T)
                x_t = torch.from_numpy(dual_batch).to(self.device)

                # Unmasked latent pass for clean subspace representation
                _, _, z_clean = self.net_.encode_latent(x_t)  # (B, C2, F/8, T/8)
                z_flat = z_clean.flatten(2)  # (B, C2, L_sp)
                z_mu = z_flat.mean(dim=2)
                z_sd = z_flat.std(dim=2, unbiased=False)
                z_q90 = torch.quantile(z_flat, 0.90, dim=2)
                lat_t = torch.cat([z_mu, z_sd, z_q90], dim=1)  # (B, 3*C2)

                # Complementary checkerboard masked-patch reconstruction in one batched pass
                x_rep = x_t.unsqueeze(1).expand(B, n_folds, 8, F_bins, t_pad).reshape(
                    B * n_folds, 8, F_bins, t_pad
                )
                m_rep = comp_masks.unsqueeze(0).expand(B, n_folds, 1, F_bins, t_pad).reshape(
                    B * n_folds, 1, F_bins, t_pad
                )
                recon_rep, _ = eval_net(x_rep, patch_mask=m_rep)
                sq_err_rep = (recon_rep - x_rep).pow(2) * m_rep  # strictly masked cells only!
                # Sum across disjoint masks -> exact out-of-context error at EVERY (c, f, t) cell
                full_masked_err = sq_err_rep.view(B, n_folds, 8, F_bins, t_pad).sum(dim=1)  # (B, 8, F, T_pad)
                frame_mse_t = full_masked_err.mean(dim=(1, 2))  # (B, T_pad)
                freq_err_t = full_masked_err.mean(dim=(1, 3))  # (B, F_bins)

                uniform_full = all(int(patches_with_len[i][1]) == t_pad for i in sub_idxs)
                if uniform_full:
                    k_top = max(1, int(math.ceil(0.10 * t_pad)))
                    top_dec_t = torch.topk(frame_mse_t, k=k_top, dim=1).values.mean(dim=1)
                    mean_err_t = frame_mse_t.mean(dim=1)
                    hybrid_rec_np = (0.55 * top_dec_t + 0.45 * mean_err_t).cpu().numpy()

                    # Instance-normalized dynamic statistics + global normalized shift + per-freq recon residual
                    inst_flat = x_t[:, :4, :, :].reshape(B, 4 * F_bins, t_pad)
                    glob_mu = x_t[:, 4:, :, :].reshape(B, 4 * F_bins, t_pad).mean(dim=2)
                    s_sd = inst_flat.std(dim=2, unbiased=False)
                    s_qs = torch.quantile(inst_flat, q_pair, dim=2)
                    s_p50, s_p95 = s_qs[0], s_qs[1]
                    s_crest = s_p95 - s_p50
                    desc_batch_np = (
                        torch.cat([lat_t, freq_err_t, glob_mu, s_sd, s_p95, s_crest], dim=1)
                        .to(torch.float32)
                        .cpu()
                        .numpy()
                    )
                    for local_b, orig_i in enumerate(sub_idxs):
                        recon_scores[orig_i] = float(hybrid_rec_np[local_b])
                        descriptors[orig_i] = desc_batch_np[local_b]
                else:
                    frame_mse = frame_mse_t.cpu().numpy()
                    freq_err_np = freq_err_t.cpu().numpy()
                    lat_vec = lat_t.cpu().numpy()
                    for local_b, orig_i in enumerate(sub_idxs):
                        t_valid = max(1, int(patches_with_len[orig_i][1]))
                        f_err = frame_mse[local_b, :t_valid]
                        k_top = max(1, int(math.ceil(0.10 * len(f_err))))
                        top_decile = float(np.partition(f_err, len(f_err) - k_top)[-k_top:].mean())
                        recon_scores[orig_i] = 0.55 * top_decile + 0.45 * float(f_err.mean())

                        inst_sub = dual_batch[local_b, :4, :, :t_valid]
                        glob_sub_mu = dual_batch[local_b, 4:, :, :t_valid].reshape(-1, t_valid).mean(axis=1)
                        stat_vec = _multiscale_statistical_summary(inst_sub)[4 * F_bins :]  # [sd, p95, crest]
                        descriptors[orig_i] = np.concatenate(
                            [lat_vec[local_b], freq_err_np[local_b], glob_sub_mu, stat_vec]
                        ).astype(np.float32)

        desc_mat = np.stack([d for d in descriptors if d is not None], axis=0)
        return recon_scores, desc_mat

    def fit_waveforms(
        self,
        wavs: Iterable[np.ndarray],
        *,
        drop_speech_band: bool = True,
    ) -> "MultiResSpectralConvNeXtDetector":
        """Featurize normal waveforms with `batched_multi_res_featurize` and fit the detector."""
        wav_list = list(wavs)
        feats = batched_multi_res_featurize(
            wav_list,
            drop_speech_band=drop_speech_band,
            device=self.device,
        )
        return self.fit(feats)

    def score_waveform(self, wav: np.ndarray, *, drop_speech_band: bool = True) -> float:
        """Featurize one waveform and return its scalar anomaly score."""
        return self.score(self.featurize_waveform(wav, drop_speech_band=drop_speech_band))

    def score_waveforms(
        self,
        wavs: Sequence[np.ndarray],
        *,
        drop_speech_band: bool = True,
    ) -> List[float]:
        """Batched multi-resolution featurization + batched ConvNeXt scoring."""
        if not wavs:
            return []
        if self.n_mels_ is not None and not self._uses_multires_frontend_:
            from .features import log_mel

            feats = [log_mel(w, drop_speech_band=drop_speech_band) for w in wavs]
        else:
            feats = batched_multi_res_featurize(
                wavs,
                drop_speech_band=drop_speech_band,
                device=self.device,
            )
        return self.score_batch(feats)

    def fit(self, mels: Iterable[np.ndarray]) -> "MultiResSpectralConvNeXtDetector":
        """Fit ConvNeXt masked-patch AE + subspace Local Mahalanobis kNN on normal clips only."""
        if torch is None:
            raise ImportError("PyTorch is required to fit MultiResSpectralConvNeXtDetector")

        feat_list = [np.asarray(m, dtype=np.float32) for m in mels]
        if len(feat_list) < 2:
            raise ValueError(
                f"At least 2 normal clip(s) required to fit MultiResSpectralConvNeXtDetector, got {len(feat_list)}"
            )
        for idx, m in enumerate(feat_list):
            if m.ndim != 2 or m.shape[0] < 1 or m.shape[1] < 1:
                raise ValueError(f"Clip {idx} must be a non-empty 2D array, got {m.shape}")
            if not np.isfinite(m).all():
                raise ValueError(f"Clip {idx} contains NaN or Inf")
        feat_dim = int(feat_list[0].shape[1])
        for idx, m in enumerate(feat_list[1:], start=1):
            if int(m.shape[1]) != feat_dim:
                raise ValueError(
                    f"Inconsistent feature dimensions: clip 0 has {feat_dim}, clip {idx} has {m.shape[1]}"
                )

        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

        self.n_mels_ = feat_dim
        self.speech_band_dropped_ = self._infer_drop_speech(feat_dim)
        self._uses_multires_frontend_ = feat_dim in (PRIVACY_FEAT_DIM, FULLBAND_FEAT_DIM)
        self._train_fingerprints_ = {self._fingerprint(m) for m in feat_list}

        ch4_clips = [_unpack_to_4channel(m) for m in feat_list]
        self.freq_bins_ = int(ch4_clips[0].shape[1])

        # Global normal spectral mean/std across all training frames: shape (4, F, 1)
        sum_c = np.zeros((4, self.freq_bins_), dtype=np.float64)
        sum_sq = np.zeros((4, self.freq_bins_), dtype=np.float64)
        total_t = 0
        for c4 in ch4_clips:
            sum_c += c4.sum(axis=2, dtype=np.float64)
            sum_sq += np.square(c4, dtype=np.float64).sum(axis=2)
            total_t += int(c4.shape[2])
        g_mu = sum_c / max(1, total_t)
        g_var = np.maximum(0.0, sum_sq / max(1, total_t) - np.square(g_mu))
        self.global_mu_ = g_mu[:, :, None].astype(np.float32)
        self.global_sd_ = (np.sqrt(g_var)[:, :, None] + 1e-4).astype(np.float32)

        # Slice all training clips into temporal patches while tracking source clip index
        all_patches: List[Tuple[np.ndarray, int]] = []
        patch_clip_ids_list: List[int] = []
        for clip_idx, c4 in enumerate(ch4_clips):
            c_patches = _slice_temporal_patches_4ch(
                c4,
                window_frames=self.window_frames,
                hop_frames=self.hop_frames,
            )
            all_patches.extend(c_patches)
            patch_clip_ids_list.extend([clip_idx] * len(c_patches))
        patch_clip_ids = np.asarray(patch_clip_ids_list, dtype=np.int32)

        # Standardize all training patches to uniform window_frames (padded to >=16, mult of 8) for fast GPU training
        target_t = max(16, int(math.ceil(self.window_frames / 8.0) * 8))
        train_raw_list: List[np.ndarray] = []
        for w_p, _ in all_patches:
            if w_p.shape[2] == target_t:
                train_raw_list.append(w_p)
            elif w_p.shape[2] < target_t:
                train_raw_list.append(
                    np.pad(w_p, ((0, 0), (0, 0), (0, target_t - w_p.shape[2])), mode="edge")
                )
            else:
                train_raw_list.append(w_p[:, :, :target_t])

        if len(train_raw_list) > self.max_patches:
            chosen = rng.choice(len(train_raw_list), size=self.max_patches, replace=False)
            train_raw_sub = np.stack([train_raw_list[i] for i in chosen], axis=0)
        else:
            train_raw_sub = np.stack(train_raw_list, axis=0)

        train_dual = self._dual_normalize_batch(train_raw_sub)  # (N_tr, 8, F, target_t)

        self.net_ = SpectralConvNeXtAutoencoder(in_channels=8, dims=self.dims).to(self.device)
        self._compiled_net_: Any = None
        if self.compile_model and hasattr(torch, "compile"):
            try:
                self._compiled_net_ = torch.compile(self.net_, dynamic=True)
            except Exception:
                self._compiled_net_ = None
        train_net = self._compiled_net_ if self._compiled_net_ is not None else self.net_
        self.net_.train()
        optimizer = torch.optim.AdamW(self.net_.parameters(), lr=self.lr, weight_decay=1e-4)
        n_tr = len(train_dual)
        eff_bs = min(self.batch_size, n_tr)
        steps_total = max(1, self.epochs * math.ceil(n_tr / eff_bs))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=steps_total, eta_min=self.lr * 0.05
        )

        pf, pt = 8, 8
        nf = max(1, self.freq_bins_ // pf)
        nt = max(1, target_t // pt)
        x_gpu_pool = torch.from_numpy(train_dual).to(self.device)

        use_bf16 = self.device.startswith("cuda") and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

        for _ in range(self.epochs):
            perm = torch.randperm(n_tr, device=self.device)
            for s_i in range(0, n_tr, eff_bs):
                b_idx = perm[s_i : s_i + eff_bs]
                xb = x_gpu_pool[b_idx]
                B_cur = xb.shape[0]
                # Sample random frequency-time patch mask + occasional full frequency/time strip mask
                p_grid = (
                    torch.rand((B_cur, 1, nf, nt), device=self.device) < self.mask_ratio
                ).float()
                p_mask = F_nn.interpolate(
                    p_grid, size=(self.freq_bins_, target_t), mode="nearest"
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(
                    device_type="cuda" if self.device.startswith("cuda") else "cpu",
                    dtype=amp_dtype,
                    enabled=use_bf16,
                ):
                    recon, _ = train_net(xb, patch_mask=p_mask)
                    diff2 = (recon.float() - xb.float()).pow(2)
                    # Focus 80% loss weight on masked regions + 20% global anchor stability
                    masked_loss = (diff2 * p_mask).sum() / p_mask.sum().clamp_min(1.0)
                    unmasked_loss = diff2.mean()
                    loss = 0.80 * masked_loss + 0.20 * unmasked_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net_.parameters(), max_norm=2.0)
                optimizer.step()
                scheduler.step()

        del x_gpu_pool
        self.net_.eval()

        # Extract out-of-context masked reconstruction scores + latent/spectral descriptors on ALL patches
        recon_tr, desc_tr = self._encode_and_recon_patches(all_patches)
        self.desc_mu_ = desc_tr.mean(axis=0).astype(np.float32)
        self.desc_sd_ = (desc_tr.std(axis=0) + 1e-5).astype(np.float32)
        desc_std = (desc_tr - self.desc_mu_) / self.desc_sd_

        n_samples, d_in = desc_std.shape
        eff_sub_dim = max(1, min(self.subspace_dim, n_samples - 1, d_in))
        if n_samples >= 3 and eff_sub_dim < d_in:
            pca = PCA(n_components=eff_sub_dim, svd_solver="randomized", random_state=self.seed)
            sub_X = pca.fit_transform(desc_std).astype(np.float64)
            self.pca_components_ = np.asarray(pca.components_, dtype=np.float32)
            self.pca_mean_ = np.asarray(pca.mean_, dtype=np.float32)
        else:
            sub_X = desc_std.astype(np.float64)
            self.pca_components_ = np.eye(d_in, dtype=np.float32)
            self.pca_mean_ = np.zeros(d_in, dtype=np.float32)

        lw = LedoitWolf().fit(sub_X)
        self.lw_location_ = np.asarray(lw.location_, dtype=np.float64)
        self.lw_precision_ = np.asarray(lw.precision_, dtype=np.float64)

        # Symmetric square root P^{1/2} so Euclidean distance in whitened space == exact Mahalanobis distance!
        eigvals, eigvecs = np.linalg.eigh(self.lw_precision_)
        eigvals_clamped = np.maximum(eigvals, 1e-8)
        self.whitening_mat_ = (eigvecs * np.sqrt(eigvals_clamped)) @ eigvecs.T  # (d_sub, d_sub)

        whitened_tr = ((sub_X - self.lw_location_) @ self.whitening_mat_).astype(np.float32)
        self.whitened_bank_ = whitened_tr
        self.effective_k_ = min(self.knn_k, max(1, len(feat_list) - 1))
        n_query = min(len(whitened_tr), self.effective_k_ + 24)
        self._nn_ = NearestNeighbors(n_neighbors=n_query).fit(whitened_tr)

        # Calibrate normal-only component medians and IQRs using strict leave-one-clip-out neighbors
        # so intra-clip overlapping sibling patches never bias kNN scale calibration!
        d_all, idx_all = self._nn_.kneighbors(whitened_tr, n_neighbors=n_query)
        knn_tr = np.empty(len(whitened_tr), dtype=np.float64)
        for p_i in range(len(whitened_tr)):
            own_clip = patch_clip_ids[p_i]
            other_mask = patch_clip_ids[idx_all[p_i]] != own_clip
            other_dists = d_all[p_i][other_mask]
            if len(other_dists) >= self.effective_k_:
                knn_tr[p_i] = float(other_dists[: self.effective_k_].mean())
            elif len(other_dists) > 0:
                knn_tr[p_i] = float(other_dists.mean())
            else:
                knn_tr[p_i] = float(d_all[p_i, -1])
        maha_tr = np.linalg.norm(whitened_tr.astype(np.float64), axis=1)

        comp_mat = np.column_stack([knn_tr, recon_tr, maha_tr])
        meds = np.median(comp_mat, axis=0)
        iqrs = np.percentile(comp_mat, 75, axis=0) - np.percentile(comp_mat, 25, axis=0)
        stds = np.std(comp_mat, axis=0)
        scales = np.maximum(iqrs / 1.349, 0.25 * stds) + 1e-6
        self.comp_medians_ = meds.astype(np.float64)
        self.comp_scales_ = scales.astype(np.float64)
        return self

    def _project_and_score_descriptors(
        self,
        recon_scores: np.ndarray,
        desc_mat: np.ndarray,
    ) -> np.ndarray:
        assert (
            self.desc_mu_ is not None
            and self.desc_sd_ is not None
            and self.pca_components_ is not None
            and self.pca_mean_ is not None
            and self.lw_location_ is not None
            and self.whitening_mat_ is not None
            and self._nn_ is not None
            and self.effective_k_ is not None
            and self.comp_medians_ is not None
            and self.comp_scales_ is not None
        )
        desc_std = (desc_mat - self.desc_mu_) / self.desc_sd_
        sub_X = ((desc_std - self.pca_mean_) @ self.pca_components_.T).astype(np.float64)
        whitened = ((sub_X - self.lw_location_) @ self.whitening_mat_).astype(np.float32)

        d_nn, _ = self._nn_.kneighbors(whitened, n_neighbors=self.effective_k_)
        s_knn = d_nn.mean(axis=1).astype(np.float64)
        s_maha = np.linalg.norm(whitened.astype(np.float64), axis=1)

        z_knn = (s_knn - self.comp_medians_[0]) / self.comp_scales_[0]
        z_rec = (recon_scores - self.comp_medians_[1]) / self.comp_scales_[1]
        z_mah = (s_maha - self.comp_medians_[2]) / self.comp_scales_[2]
        raw_fused = self.w_knn * z_knn + self.w_recon * z_rec + self.w_maha * z_mah
        # Soft-shifted positive score (monotone transformation preserving ROC-AUC & conformal order!)
        return np.log1p(np.exp(np.clip(raw_fused, -20.0, 50.0)))

    def score(self, mel: np.ndarray) -> float:
        """Score a 2D multi-res or log-mel clip/chunk and aggregate across temporal windows."""
        if self.n_mels_ is None:
            raise RuntimeError("MultiResSpectralConvNeXtDetector must be fit() before calling score()")
        arr = np.asarray(mel, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 1:
            raise ValueError(f"Expected non-empty 2D feature array, got {arr.shape}")
        if not np.isfinite(arr).all():
            raise ValueError("Feature array contains NaN or Inf")
        if int(arr.shape[1]) != self.n_mels_:
            raise ValueError(
                f"MultiResSpectralConvNeXtDetector.score(): feature dimension mismatch: detector was fit with "
                f"n_mels={self.n_mels_} (speech_band_dropped={self.speech_band_dropped_}), "
                f"but received {arr.shape[1]} bins"
            )

        ch4 = _unpack_to_4channel(arr)
        patches = _slice_temporal_patches_4ch(
            ch4,
            window_frames=self.window_frames,
            hop_frames=self.hop_frames,
        )
        recon_scores, desc_mat = self._encode_and_recon_patches(patches)
        win_scores = self._project_and_score_descriptors(recon_scores, desc_mat)

        if len(win_scores) == 1 or self.pooling == "mean":
            return float(np.mean(win_scores))
        if self.pooling == "p95":
            return float(np.percentile(win_scores, 95))
        return float(np.max(win_scores))

    def score_batch(self, mels: Sequence[np.ndarray]) -> List[float]:
        """Batched GPU scoring over multiple clips/chunks with identical numerical semantics."""
        if not mels:
            return []
        if self.n_mels_ is None:
            raise RuntimeError("MultiResSpectralConvNeXtDetector must be fit() before calling score_batch()")

        flat_patches: List[Tuple[np.ndarray, int]] = []
        clip_slices: List[Tuple[int, int]] = []
        for idx, mel in enumerate(mels):
            arr = np.asarray(mel, dtype=np.float32)
            if arr.ndim != 2 or arr.shape[0] < 1 or int(arr.shape[1]) != self.n_mels_:
                raise ValueError(f"Invalid clip {idx} shape {arr.shape} (expected (*, {self.n_mels_}))")
            if not np.isfinite(arr).all():
                raise ValueError(f"Clip {idx} contains NaN or Inf")
            ps = _slice_temporal_patches_4ch(
                _unpack_to_4channel(arr),
                window_frames=self.window_frames,
                hop_frames=self.hop_frames,
            )
            s0 = len(flat_patches)
            flat_patches.extend(ps)
            clip_slices.append((s0, len(flat_patches)))

        recon_all, desc_all = self._encode_and_recon_patches(flat_patches)
        win_all = self._project_and_score_descriptors(recon_all, desc_all)

        out: List[float] = []
        for s0, s1 in clip_slices:
            ws = win_all[s0:s1]
            if len(ws) == 1 or self.pooling == "mean":
                out.append(float(np.mean(ws)))
            elif self.pooling == "p95":
                out.append(float(np.percentile(ws, 95)))
            else:
                out.append(float(np.max(ws)))
        return out

    def export_bundle_state(self) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        """Export metadata and non-pickle NumPy arrays for `save_detector_bundle`."""
        if self.net_ is None or self.n_mels_ is None:
            raise RuntimeError("Detector must be fit() before exporting bundle")
        state_arrays: Dict[str, np.ndarray] = {
            "global_mu": np.asarray(self.global_mu_, dtype=np.float32),
            "global_sd": np.asarray(self.global_sd_, dtype=np.float32),
            "desc_mu": np.asarray(self.desc_mu_, dtype=np.float32),
            "desc_sd": np.asarray(self.desc_sd_, dtype=np.float32),
            "pca_components": np.asarray(self.pca_components_, dtype=np.float32),
            "pca_mean": np.asarray(self.pca_mean_, dtype=np.float32),
            "lw_location": np.asarray(self.lw_location_, dtype=np.float64),
            "lw_precision": np.asarray(self.lw_precision_, dtype=np.float64),
            "whitening_mat": np.asarray(self.whitening_mat_, dtype=np.float64),
            "whitened_bank": np.asarray(self.whitened_bank_, dtype=np.float32),
            "comp_medians": np.asarray(self.comp_medians_, dtype=np.float64),
            "comp_scales": np.asarray(self.comp_scales_, dtype=np.float64),
        }
        sd_keys: List[str] = []
        for k, tensor in self.net_.state_dict().items():
            arr_key = f"pt_{k.replace('.', '__')}"
            sd_keys.append(k)
            state_arrays[arr_key] = tensor.detach().cpu().float().numpy()

        extra_meta: Dict[str, Any] = {
            "dims": list(self.dims),
            "freq_bins": int(self.freq_bins_ or 0),
            "uses_multires_frontend": bool(self._uses_multires_frontend_),
            "subspace_dim": int(self.subspace_dim),
            "knn_k": int(self.knn_k),
            "effective_k": int(self.effective_k_ or 1),
            "w_knn": float(self.w_knn),
            "w_recon": float(self.w_recon),
            "w_maha": float(self.w_maha),
            "pt_state_keys": sd_keys,
        }
        return extra_meta, state_arrays

    @classmethod
    def from_bundle_state(
        cls,
        meta: Dict[str, Any],
        archive: Any,
        *,
        device: Optional[str] = None,
    ) -> "MultiResSpectralConvNeXtDetector":
        """Reconstruct a fitted `MultiResSpectralConvNeXtDetector` from `allow_pickle=False` `.npz`."""
        if torch is None:
            raise ImportError("PyTorch is required to load MultiResSpectralConvNeXtDetector weights")
        det = cls(
            dims=tuple(meta["dims"]),
            subspace_dim=int(meta["subspace_dim"]),
            knn_k=int(meta["knn_k"]),
            w_knn=float(meta["w_knn"]),
            w_recon=float(meta["w_recon"]),
            w_maha=float(meta["w_maha"]),
            pooling=str(meta.get("pooling", "max_window")),
            window_frames=int(meta.get("window_frames", 64)),
            hop_frames=int(meta.get("hop_frames", 32)),
            device=device,
        )
        det.n_mels_ = int(meta["n_mels"])
        det.freq_bins_ = int(meta["freq_bins"])
        det.speech_band_dropped_ = meta.get("drop_speech_band")
        det._uses_multires_frontend_ = bool(meta.get("uses_multires_frontend", False))
        det.effective_k_ = int(meta["effective_k"])

        det.global_mu_ = np.asarray(archive["global_mu"], dtype=np.float32)
        det.global_sd_ = np.asarray(archive["global_sd"], dtype=np.float32)
        det.desc_mu_ = np.asarray(archive["desc_mu"], dtype=np.float32)
        det.desc_sd_ = np.asarray(archive["desc_sd"], dtype=np.float32)
        det.pca_components_ = np.asarray(archive["pca_components"], dtype=np.float32)
        det.pca_mean_ = np.asarray(archive["pca_mean"], dtype=np.float32)
        det.lw_location_ = np.asarray(archive["lw_location"], dtype=np.float64)
        det.lw_precision_ = np.asarray(archive["lw_precision"], dtype=np.float64)
        det.whitening_mat_ = np.asarray(archive["whitening_mat"], dtype=np.float64)
        det.whitened_bank_ = np.asarray(archive["whitened_bank"], dtype=np.float32)
        det.comp_medians_ = np.asarray(archive["comp_medians"], dtype=np.float64)
        det.comp_scales_ = np.asarray(archive["comp_scales"], dtype=np.float64)

        det._nn_ = NearestNeighbors(
            n_neighbors=min(len(det.whitened_bank_), det.effective_k_ + 1)
        ).fit(det.whitened_bank_)

        net = SpectralConvNeXtAutoencoder(in_channels=8, dims=det.dims)
        sd = {}
        for k in meta["pt_state_keys"]:
            arr_key = f"pt_{k.replace('.', '__')}"
            sd[k] = torch.from_numpy(np.asarray(archive[arr_key], dtype=np.float32))
        net.load_state_dict(sd)
        det.net_ = net.to(det.device).eval()
        return det
