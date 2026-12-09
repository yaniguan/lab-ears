"""Frozen-encoder clip embeddings + domain-wise kNN (#44).

A :class:`ClipEncoder` maps a 16 kHz mono waveform to layer-wise
mean-pooled embeddings of shape ``(n_layers, dim)``. Two encoders ship:

* :class:`LogMelStatsEncoder`: CPU-only, no downloads. "Layer" 0 is the
  per-bin mean of the log-mel spectrogram and layer 1 the per-bin std, so
  the extraction / layer-scan / kNN pipeline runs end to end in tests.
* :class:`BEATsEncoder`: a frozen BEATs checkpoint (e.g. iter3 AS2M). It
  needs ``torch`` and the upstream ``BEATs.py`` model file on the Python
  path; neither is a dependency of this repo, and nothing is downloaded.

To respect the privacy contract, :class:`EmbeddingKNNDetector` applies the
same pre-STFT 300-3400 Hz full-clip notch as :func:`acoustic.features.log_mel`
to the waveform *before* the encoder sees it, and records the retained band
in ``retained_band_hz_``.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score

from .domain_knn import domain_knn_scores
from .features import SPEECH_BAND_HZ, SR, log_mel


def notch_speech_band(wav: np.ndarray, sr: int = SR, band: Tuple[float, float] = SPEECH_BAND_HZ) -> np.ndarray:
    """Zero ``band`` in the full-clip spectrum (same notch as ``log_mel(..., drop_speech_band=True)``)."""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim != 1 or x.size == 0:
        raise ValueError(f"expected a non-empty 1D waveform, got shape {x.shape}")
    spec = np.fft.rfft(x.astype(np.float64, copy=False))
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sr)
    spec[(freqs >= band[0]) & (freqs <= band[1])] = 0.0
    return np.fft.irfft(spec, n=x.size).astype(np.float32)


def retained_band_hz(drop_speech_band: bool, sr: int = SR) -> List[List[float]]:
    nyq = float(sr) / 2.0
    if not drop_speech_band:
        return [[0.0, nyq]]
    return [[0.0, float(SPEECH_BAND_HZ[0])], [float(SPEECH_BAND_HZ[1]), nyq]]


class ClipEncoder:
    """Interface: ``embed(wav) -> (n_layers, dim)`` float array."""

    name = "encoder"
    n_layers = 1

    def embed(self, wav: np.ndarray) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class LogMelStatsEncoder(ClipEncoder):
    """Two pseudo-layers: per-bin mean and per-bin std of the 64-bin log-mel."""

    name = "logmel_stats"
    n_layers = 2

    def embed(self, wav: np.ndarray) -> np.ndarray:
        mel = log_mel(np.asarray(wav, dtype=np.float32), drop_speech_band=False)
        return np.stack([mel.mean(axis=0), mel.std(axis=0)]).astype(np.float32)


class BEATsEncoder(ClipEncoder):
    """Frozen BEATs; returns every transformer layer's output, mean-pooled over time.

    ``checkpoint`` is a local ``.pt`` file such as ``BEATs_iter3_AS2M.pt``.
    The ``BEATs`` and ``BEATsConfig`` classes are imported from the module
    named by ``module`` (default ``BEATs``, i.e. ``BEATs.py`` from the
    upstream release placed on ``PYTHONPATH``).
    """

    name = "beats"

    def __init__(self, checkpoint: Path | str, *, module: str = "BEATs", device: str = "cpu"):
        import importlib

        import torch

        mod = importlib.import_module(module)
        ckpt = torch.load(str(checkpoint), map_location="cpu")
        self.model = mod.BEATs(mod.BEATsConfig(ckpt["cfg"]))
        self.model.load_state_dict(ckpt["model"])
        self.model.eval().to(device)
        self.device = device
        self._torch = torch
        self.layers = list(self.model.encoder.layers)
        self.n_layers = len(self.layers)

    def embed(self, wav: np.ndarray) -> np.ndarray:
        torch = self._torch
        outs: List[np.ndarray] = []

        def hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out  # (T, B, C) inside the BEATs encoder
            outs.append(h.mean(dim=0)[0].detach().float().cpu().numpy())

        handles = [layer.register_forward_hook(hook) for layer in self.layers]
        try:
            with torch.inference_mode():
                x = torch.from_numpy(np.asarray(wav, dtype=np.float32))[None].to(self.device)
                pad = torch.zeros_like(x, dtype=torch.bool)
                self.model.extract_features(x, padding_mask=pad)
        finally:
            for h in handles:
                h.remove()
        if len(outs) != self.n_layers:
            raise RuntimeError(f"captured {len(outs)} layer outputs, expected {self.n_layers}")
        return np.stack(outs).astype(np.float32)


def extract_embeddings(encoder: ClipEncoder, wavs: Sequence[np.ndarray], *, drop_speech_band: bool) -> np.ndarray:
    """Return ``(n_clips, n_layers, dim)`` embeddings, notching the waveform first if requested."""
    if len(wavs) == 0:
        raise ValueError("no waveforms to embed")
    prep = notch_speech_band if drop_speech_band else (lambda w: np.asarray(w, dtype=np.float32))
    return np.stack([encoder.embed(prep(w)) for w in wavs])


def select_layer_on_source(
    train_X: np.ndarray,
    train_domains: Sequence[str],
    test_X: np.ndarray,
    test_names: Sequence[str],
    *,
    k: int = 5,
) -> Tuple[int, List[float]]:
    """Pick the layer with the best domain-wise kNN AUC on source-domain test clips only.

    Target-domain clips are never looked at, so the target AUC stays a
    held-out number.
    """
    tr, te = np.asarray(train_X), np.asarray(test_X)
    if tr.ndim != 3 or te.ndim != 3 or tr.shape[1:] != te.shape[1:]:
        raise ValueError("train_X and test_X must be (n_clips, n_layers, dim) with matching layers")
    src = np.array(["_source_" in n for n in test_names], dtype=bool)
    y = np.array(["_anomaly_" in n for n in test_names], dtype=int)[src]
    if len(set(y.tolist())) != 2:
        raise ValueError("source-domain test clips need both normal and anomaly labels for layer selection")
    aucs = []
    for layer in range(tr.shape[1]):
        s = domain_knn_scores(tr[:, layer], train_domains, te[src, layer], k=k)
        aucs.append(round(float(roc_auc_score(y, s)), 4))
    return int(np.argmax(aucs)), aucs


class EmbeddingKNNDetector:
    """Domain-wise kNN over one layer of a frozen :class:`ClipEncoder` (waveform in, score out)."""

    name = "embedding_knn"

    def __init__(self, encoder: ClipEncoder, *, layer: int = -1, k: int = 5, drop_speech_band: bool = True,
                 domain_aware: bool = True, density_norm: bool = True):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        self.encoder, self.layer, self.k = encoder, int(layer), int(k)
        self.drop_speech_band = bool(drop_speech_band)
        self.domain_aware, self.density_norm = bool(domain_aware), bool(density_norm)
        self.retained_band_hz_ = retained_band_hz(self.drop_speech_band)
        self.train_X_: Optional[np.ndarray] = None

    def _embed(self, wavs: Sequence[np.ndarray]) -> np.ndarray:
        return extract_embeddings(self.encoder, wavs, drop_speech_band=self.drop_speech_band)[:, self.layer]

    def fit(self, wavs: Sequence[np.ndarray], domains: Optional[Sequence[str]] = None) -> "EmbeddingKNNDetector":
        if self.domain_aware and domains is None:
            raise ValueError("domain_aware=True needs one domain label per training clip")
        self.train_X_ = self._embed(wavs)
        self.train_domains_ = list(domains) if (self.domain_aware and domains is not None) else None
        return self

    def score_batch(self, wavs: Sequence[np.ndarray]) -> np.ndarray:
        if self.train_X_ is None:
            raise RuntimeError("EmbeddingKNNDetector must be fit() before scoring")
        return domain_knn_scores(self.train_X_, self.train_domains_, self._embed(wavs), k=self.k,
                                 density_norm=self.density_norm and self.domain_aware)

    def score(self, wav: np.ndarray) -> float:
        return float(self.score_batch([wav])[0])


class BEATsKNNDetector(EmbeddingKNNDetector):
    """:class:`EmbeddingKNNDetector` with a frozen :class:`BEATsEncoder`."""

    name = "beats_knn"

    def __init__(self, checkpoint: Path | str, *, layer: int = -1, k: int = 5, drop_speech_band: bool = True,
                 domain_aware: bool = True, module: str = "BEATs", device: str = "cpu"):
        super().__init__(BEATsEncoder(checkpoint, module=module, device=device), layer=layer, k=k,
                         drop_speech_band=drop_speech_band, domain_aware=domain_aware)


ENCODERS = {"logmel_stats": LogMelStatsEncoder, "beats": BEATsEncoder}

__all__ = [
    "BEATsEncoder",
    "BEATsKNNDetector",
    "ClipEncoder",
    "ENCODERS",
    "EmbeddingKNNDetector",
    "LogMelStatsEncoder",
    "extract_embeddings",
    "notch_speech_band",
    "retained_band_hz",
    "select_layer_on_source",
]
