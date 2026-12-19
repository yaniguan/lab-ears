"""Domain-aware kNN anomaly scoring with per-domain local density normalization (#44).

DCASE 2023 Task 2 training sets are dominated by source-domain clips with
only a handful of target-domain clips. A single kNN memory bank lets the
dense source domain drown out the sparse target domain. Here each domain
keeps its own bank; a test vector's mean distance to its k nearest bank
members is divided by those members' own mean k-NN distance inside the bank
(local density normalization), and the clip score is the minimum over
domains.

:func:`domain_knn_scores` works on any fixed-length embeddings (log-mel clip
vectors, or frozen encoder embeddings cached to disk).
:class:`DomainAwareKNNDetector` wraps it with the log-mel clip-vector
features used by :class:`acoustic.detect.KNNDetector`.
:func:`chunk_streaming_false_alarms` calibrates a streaming threshold on
clip-grouped out-of-fold 2 s chunk vectors and counts false alarms per hour
on normal test streams, mirroring ``acoustic.evaluate`` for vector inputs.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np
from sklearn.neighbors import NearestNeighbors

from .detect import _conformal_threshold_from_scores
from .features import clip_vector, mel_windows

POOLED = "pooled"


def domain_from_name(name: str) -> str:
    """DCASE file names carry ``_source_`` or ``_target_``."""
    return "source" if "_source_" in name else "target"


class _Bank:
    """One kNN memory bank, optionally with per-member local density."""

    def __init__(self, X: np.ndarray, k: int, density_norm: bool):
        if len(X) == 0:
            raise ValueError("a memory bank needs at least one row")
        self.k = max(1, min(int(k), len(X) - 1 if len(X) > 1 else 1))
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(X)
        if density_norm and len(X) > 1:
            d, _ = NearestNeighbors(n_neighbors=self.k + 1).fit(X).kneighbors(X)
            self.local = np.maximum(d[:, 1:].mean(axis=1), 1e-12)  # drop the self match
        else:
            self.local = None

    def score(self, Q: np.ndarray) -> np.ndarray:
        d, idx = self.nn.kneighbors(Q)
        s = d.mean(axis=1)
        if self.local is not None:
            s = s / self.local[idx].mean(axis=1)
        return s


def _fit_banks(X: np.ndarray, domains: np.ndarray, k: int, density_norm: bool) -> Dict[str, _Bank]:
    return {d: _Bank(X[domains == d], k, density_norm) for d in sorted(set(domains.tolist()))}


def _min_over_banks(banks: Dict[str, _Bank], Q: np.ndarray) -> np.ndarray:
    return np.min(np.stack([b.score(Q) for b in banks.values()]), axis=0)


def _domain_array(train_domains: Optional[Sequence[str]], n: int) -> np.ndarray:
    if train_domains is None:
        return np.full(n, POOLED)
    dom = np.asarray([str(d) for d in train_domains])
    if dom.size != n:
        raise ValueError("one domain label per training row is required")
    return dom


def domain_knn_scores(
    train_X: np.ndarray,
    train_domains: Optional[Sequence[str]],
    test_X: np.ndarray,
    *,
    k: int = 5,
    density_norm: bool = True,
    standardize: bool = True,
) -> np.ndarray:
    """Minimum over domains of (density-normalized) mean kNN distance.

    ``train_domains=None`` puts every row in one pooled bank, which with
    ``density_norm=False`` reproduces the committed ``KNNDetector`` score.
    """
    X = np.asarray(train_X, dtype=np.float64)
    Q = np.asarray(test_X, dtype=np.float64)
    if X.ndim != 2 or Q.ndim != 2 or X.shape[1] != Q.shape[1]:
        raise ValueError("train_X and test_X must be 2D with the same width")
    dom = _domain_array(train_domains, len(X))
    if standardize:
        mu, sd = X.mean(axis=0), X.std(axis=0) + 1e-8
        X, Q = (X - mu) / sd, (Q - mu) / sd
    return _min_over_banks(_fit_banks(X, dom, k, density_norm), Q)


def chunk_streaming_false_alarms(
    train_X: np.ndarray,
    train_domains: Optional[Sequence[str]],
    train_chunk_X: np.ndarray,
    train_chunk_clip: Sequence[int],
    test_chunk_X: np.ndarray,
    test_chunk_clip: Sequence[int],
    test_names: Sequence[str],
    test_durations_s: Sequence[float],
    *,
    k: int = 5,
    density_norm: bool = True,
    quantile: float = 0.99,
    n_folds: int = 20,
) -> Dict[str, object]:
    """Streaming false alarms per hour with a threshold calibrated on 2 s chunks.

    The memory banks hold full-clip vectors (``train_X``), as in
    ``acoustic.evaluate``. The threshold is the conformal ``quantile`` of
    clip-grouped out-of-fold chunk scores: each fold holds out whole training
    clips, refits the banks on the rest, and scores every chunk of the
    held-out clips. False alarms are chunks of ``_normal_`` test clips above
    the threshold, divided by the normal test duration in hours.
    """
    if not 0.0 < quantile <= 1.0:
        raise ValueError(f"quantile must be in (0, 1], got {quantile}")
    X = np.asarray(train_X, dtype=np.float64)
    CX = np.asarray(train_chunk_X, dtype=np.float64)
    TX = np.asarray(test_chunk_X, dtype=np.float64)
    c_clip = np.asarray(train_chunk_clip, dtype=int)
    t_clip = np.asarray(test_chunk_clip, dtype=int)
    if len(CX) != len(c_clip) or len(TX) != len(t_clip):
        raise ValueError("one clip index per chunk row is required")
    if len(test_names) != len(test_durations_s):
        raise ValueError("one duration per test clip is required")
    dom = _domain_array(train_domains, len(X))
    n = len(X)
    if n < 2:
        raise ValueError("out-of-fold calibration needs at least 2 training clips")

    oof: List[np.ndarray] = []
    k_folds = min(n_folds, n)
    fold_buckets: List[List[int]] = [[] for _ in range(k_folds)]
    for dom_val in sorted(set(dom.tolist())):
        dom_idx = np.flatnonzero(dom == dom_val)
        for pos, idx in enumerate(dom_idx):
            fold_buckets[pos % k_folds].append(int(idx))
    for fold in (np.asarray(b, dtype=int) for b in fold_buckets if b):
        keep = np.ones(n, dtype=bool)
        keep[fold] = False
        q_rows = np.isin(c_clip, fold)
        if not q_rows.any():
            continue
        oof.append(domain_knn_scores(X[keep], dom[keep], CX[q_rows], k=k, density_norm=density_norm))
    cal = np.concatenate(oof)
    thr = _conformal_threshold_from_scores(cal, float(quantile), parametric_small_sample=True)

    test_scores = domain_knn_scores(X, dom, TX, k=k, density_norm=density_norm)
    normal = np.array(["_anomaly_" not in nm for nm in test_names], dtype=bool)
    normal_chunk = normal[t_clip]
    fa = int(np.sum(test_scores[normal_chunk] > thr))
    normal_s = float(np.sum(np.asarray(test_durations_s, dtype=np.float64)[normal]))
    clip_max = np.full(len(test_names), -np.inf)
    np.maximum.at(clip_max, t_clip, test_scores)
    return {
        "calibration_mode": "oof_chunk_conformal",
        "calibration_quantile": float(quantile),
        "target_chunk_fpr": round(1.0 - float(quantile), 6),
        "calibration_chunks": int(cal.size),
        "streaming_threshold": round(float(thr), 6),
        "normal_chunks_total": int(normal_chunk.sum()),
        "false_alarm_chunks": fa,
        "normal_chunk_fpr": round(fa / max(1, int(normal_chunk.sum())), 4),
        "false_alarms_per_hour": round(3600.0 * fa / normal_s, 3) if normal_s > 0 else 0.0,
        "streaming_clip_scores": clip_max.tolist(),
    }


class DomainAwareKNNDetector:
    """kNN detector with one memory bank per domain (``fit(mels, domains)``)."""

    name = "knn_domain"

    def __init__(self, k: int = 5, *, pooling: str = "mean", window_frames: int = 64, hop_frames: int = 32,
                 density_norm: bool = True):
        if k < 1:
            raise ValueError(f"k must be >= 1, got {k}")
        if pooling not in ("mean", "max_window", "p95"):
            raise ValueError(f"unsupported pooling {pooling!r}")
        self.k, self.pooling = int(k), pooling
        self.window_frames, self.hop_frames = int(window_frames), int(hop_frames)
        self.density_norm = bool(density_norm)
        self.n_mels_: Optional[int] = None
        self._banks: Dict[str, _Bank] = {}

    def _vectors(self, mel: np.ndarray) -> List[np.ndarray]:
        if self.pooling == "mean":
            return [clip_vector(mel, pooling="mean")]
        return [clip_vector(w, pooling="mean") for w in mel_windows(mel, self.window_frames, self.hop_frames)]

    def fit(self, mels: Iterable[np.ndarray], domains: Sequence[str]) -> "DomainAwareKNNDetector":
        mel_list = [np.asarray(m, dtype=np.float32) for m in mels]
        if not mel_list:
            raise ValueError("DomainAwareKNNDetector needs at least one clip")
        if len(domains) != len(mel_list):
            raise ValueError("one domain label per clip is required")
        self.n_mels_ = int(mel_list[0].shape[1])
        rows, labs = [], []
        for m, d in zip(mel_list, domains):
            for v in self._vectors(m):
                rows.append(v)
                labs.append(str(d))
        X = np.stack(rows).astype(np.float64)
        self.mu_, self.sd_ = X.mean(axis=0), X.std(axis=0) + 1e-8
        lab = np.asarray(labs)
        self._banks = _fit_banks((X - self.mu_) / self.sd_, lab, self.k, self.density_norm)
        self.domain_counts_ = {d: int(np.sum(lab == d)) for d in self._banks}
        return self

    def score(self, mel: np.ndarray) -> float:
        if not self._banks:
            raise RuntimeError("DomainAwareKNNDetector must be fit() before score()")
        arr = np.asarray(mel, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != self.n_mels_:
            raise ValueError(f"expected mel with {self.n_mels_} bins, got shape {arr.shape}")
        Q = (np.stack(self._vectors(arr)).astype(np.float64) - self.mu_) / self.sd_
        win = _min_over_banks(self._banks, Q)
        if len(win) == 1 or self.pooling == "mean":
            return float(np.mean(win))
        return float(np.percentile(win, 95) if self.pooling == "p95" else np.max(win))


__all__ = [
    "POOLED",
    "DomainAwareKNNDetector",
    "chunk_streaming_false_alarms",
    "domain_from_name",
    "domain_knn_scores",
]
