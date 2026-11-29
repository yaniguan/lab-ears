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

import math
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
            mu = x.mean(dim=1, keepdim=True)
            var = (x - mu).pow(2).mean(dim=1, keepdim=True)
            x_hat = (x - mu) / torch.sqrt(var + self.eps)
            return x_hat * self.weight.view(1, -1, 1, 1) + self.bias.view(1, -1, 1, 1)


    class _SpectralConvNeXtBlock2d(nn.Module):
        """2D Depthwise-Separable Spectral-Temporal ConvNeXt block with layer-scale residual."""

        def __init__(
            self,
            dim: int,
            *,
            kernel_size: Tuple[int, int] = (5, 7),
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
            h = self.dwconv(x)
            h = self.norm(h)
            h = self.pwconv1(h)
            h = self.act(h)
            h = self.pwconv2(h)
            return residual + self.gamma.view(1, -1, 1, 1) * h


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
                nn.Conv2d(in_channels, c0, kernel_size=3, padding=1),
                _ChannelLayerNorm2d(c0),
            )
            self.enc1 = nn.Sequential(
                _SpectralConvNeXtBlock2d(c0, kernel_size=(5, 7)),
                _SpectralConvNeXtBlock2d(c0, kernel_size=(5, 7)),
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
                _SpectralConvNeXtBlock2d(c2, kernel_size=(3, 5)),
                _SpectralConvNeXtBlock2d(c2, kernel_size=(3, 5)),
            )

            self.up2 = nn.ConvTranspose2d(c2, c1, kernel_size=2, stride=2)
            self.dec2 = _SpectralConvNeXtBlock2d(c1, kernel_size=(5, 5))
            self.up1 = nn.ConvTranspose2d(c1, c0, kernel_size=2, stride=2)
            self.dec1 = _SpectralConvNeXtBlock2d(c0, kernel_size=(5, 7))
            self.head = nn.Conv2d(c0, in_channels, kernel_size=1)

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
            if u0.shape[-2:] != target_hw:
                u0 = F_nn.interpolate(u0, size=target_hw, mode="bilinear", align_corners=False)
            return self.head(u0)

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
        w_knn: float = 0.50,
        w_recon: float = 0.30,
        w_maha: float = 0.20,
        pooling: str = "mean",
        window_frames: int = 64,
        hop_frames: int = 32,
        max_patches: int = 6000,
        seed: int = 0,
        device: Optional[str] = None,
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
        """Build 4 disjoint 25% `(4, 1, F, T_pad)` patch masks covering 100% of `(F, T_pad)`."""
        pf, pt = 8, 8
        nf = max(1, F_bins // pf)
        nt = max(1, T_pad // pt)
        grid_f = torch.arange(nf, device=device).view(nf, 1)
        grid_t = torch.arange(nt, device=device).view(1, nt)
        mod4 = (grid_f * 2 + (grid_t % 2) + (grid_t // 2)) % 4  # (nf, nt) in {0,1,2,3}
        masks = []
        for k in range(4):
            m_grid = (mod4 == k).float().unsqueeze(0).unsqueeze(0)  # (1, 1, nf, nt)
            m_full = F_nn.interpolate(m_grid, size=(F_bins, T_pad), mode="nearest")
            masks.append(m_full)
        return torch.cat(masks, dim=0)  # (4, 1, F, T_pad)

    @torch.no_grad() if torch is not None else (lambda fn: fn)  # type: ignore[misc]
    def _encode_and_recon_patches(
        self,
        patches_with_len: Sequence[Tuple[np.ndarray, int]],
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(top_decile_recon_errors[N], descriptors[N, D_desc])` for `N` patches."""
        if torch is None or self.net_ is None:
            raise RuntimeError("PyTorch SpectralConvNeXtAutoencoder is not initialized")
        self.net_.eval()

        # Group patches by padded temporal length T_pad (almost all have T_pad == 64)
        N = len(patches_with_len)
        recon_scores = np.zeros(N, dtype=np.float64)
        descriptors: List[Optional[np.ndarray]] = [None] * N

        by_tpad: Dict[int, List[int]] = {}
        for idx, (w_p, _) in enumerate(patches_with_len):
            by_tpad.setdefault(int(w_p.shape[2]), []).append(idx)

        for t_pad, idxs in by_tpad.items():
            F_bins = int(patches_with_len[idxs[0]][0].shape[1])
            comp_masks = self._make_complementary_patch_masks(F_bins, t_pad, self.device)  # (4, 1, F, T)

            for start_i in range(0, len(idxs), self.batch_size):
                sub_idxs = idxs[start_i : start_i + self.batch_size]
                B = len(sub_idxs)
                raw_batch = np.stack([patches_with_len[i][0] for i in sub_idxs], axis=0)  # (B, 4, F, T)
                dual_batch = self._dual_normalize_batch(raw_batch)  # (B, 8, F, T)
                x_t = torch.from_numpy(dual_batch).to(self.device)

                # Unmasked latent pass for clean subspace representation
                _, _, z_clean = self.net_.encode_latent(x_t)  # (B, C2, F/4, T/4)
                z_flat = z_clean.flatten(2)  # (B, C2, L_sp)
                z_mu = z_flat.mean(dim=2)
                z_sd = z_flat.std(dim=2, unbiased=False)
                z_q90 = torch.quantile(z_flat, 0.90, dim=2)
                lat_vec = torch.cat([z_mu, z_sd, z_q90], dim=1).cpu().numpy()  # (B, 3*C2)

                # 4-fold complementary masked-patch reconstruction in one batched pass
                x_rep = x_t.unsqueeze(1).expand(B, 4, 8, F_bins, t_pad).reshape(B * 4, 8, F_bins, t_pad)
                m_rep = comp_masks.unsqueeze(0).expand(B, 4, 1, F_bins, t_pad).reshape(
                    B * 4, 1, F_bins, t_pad
                )
                recon_rep, _ = self.net_(x_rep, patch_mask=m_rep)
                sq_err_rep = (recon_rep - x_rep).pow(2) * m_rep  # strictly masked cells only!
                # Sum across the 4 disjoint masks -> exact out-of-context error at EVERY (c, f, t) cell
                full_masked_err = sq_err_rep.view(B, 4, 8, F_bins, t_pad).sum(dim=1)  # (B, 8, F, T_pad)
                frame_mse = full_masked_err.mean(dim=(1, 2)).cpu().numpy()  # (B, T_pad)

                for local_b, orig_i in enumerate(sub_idxs):
                    t_valid = max(1, int(patches_with_len[orig_i][1]))
                    f_err = frame_mse[local_b, :t_valid]
                    k_top = max(1, int(math.ceil(0.10 * len(f_err))))
                    top_decile = float(np.partition(f_err, len(f_err) - k_top)[-k_top:].mean())
                    recon_scores[orig_i] = top_decile

                    stat_vec = _multiscale_statistical_summary(raw_batch[local_b, :, :, :t_valid])
                    descriptors[orig_i] = np.concatenate([lat_vec[local_b], stat_vec]).astype(np.float32)

        desc_mat = np.stack([d for d in descriptors if d is not None], axis=0)
        return recon_scores, desc_mat

    def fit_waveforms(
        self,
        wavs: Iterable[np.ndarray],
        *,
        drop_speech_band: bool = True,
    ) -> "MultiResSpectralConvNeXtDetector":
        """Featurize normal waveforms with `multi_res_featurize` and fit the detector."""
        feats = [multi_res_featurize(w, drop_speech_band=drop_speech_band) for w in wavs]
        return self.fit(feats)

    def score_waveform(self, wav: np.ndarray, *, drop_speech_band: bool = True) -> float:
        """Featurize one waveform and return its scalar anomaly score."""
        return self.score(self.featurize_waveform(wav, drop_speech_band=drop_speech_band))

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
                    recon, _ = self.net_(xb, patch_mask=p_mask)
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
