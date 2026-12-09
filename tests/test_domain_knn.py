"""Offline tests for domain-wise kNN, frozen-encoder embeddings and the #44 benchmark scripts."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from sklearn.metrics import roc_auc_score

from acoustic.detect import KNNDetector
from acoustic.domain_knn import (
    DomainAwareKNNDetector,
    chunk_streaming_false_alarms,
    domain_from_name,
    domain_knn_scores,
)
from acoustic.embedding_knn import (
    BEATsKNNDetector,
    EmbeddingKNNDetector,
    LogMelStatsEncoder,
    extract_embeddings,
    notch_speech_band,
    select_layer_on_source,
)
from acoustic.features import SR, clip_vector, log_mel

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def _clip(rng, f0=120.0, knock=False, seconds=1.0):
    t = np.arange(int(SR * seconds)) / SR
    f = f0 * (1 + 0.01 * rng.standard_normal())
    x = sum(a * np.sin(2 * np.pi * k * f * t + rng.uniform(0, 6.28)) for k, a in [(1, 0.5), (2, 0.2), (3, 0.1)])
    x = x + 0.02 * rng.standard_normal(len(t))
    if knock:
        for c in np.arange(0.05, seconds, 0.2):
            i = int(c * SR)
            n = min(200, len(x) - i)
            x[i : i + n] += 0.6 * rng.standard_normal(n) * np.exp(-np.arange(n) / 40)
    return x.astype(np.float32)


def _two_domain_vectors(seed=0):
    """Dense source cluster, sparse wide target cluster (8 clips), as in DCASE 2023."""
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(0, 1, (300, 2)), rng.normal(0, 3, (8, 2)) + [40, 0]])
    dom = ["source"] * 300 + ["target"] * 8
    Q = np.vstack([
        rng.normal(0, 1, (40, 2)),
        rng.normal(0, 1, (40, 2)) + [5, 0],
        rng.normal(0, 3, (40, 2)) + [40, 0],
        rng.normal(0, 3, (40, 2)) + [40, 15],
    ])
    y = np.r_[np.zeros(40), np.ones(40), np.zeros(40), np.ones(40)]
    return X, dom, Q, y


def test_domain_from_name():
    assert domain_from_name("section_00_source_test_normal_0001_x.wav") == "source"
    assert domain_from_name("section_00_target_train_normal_0001_x.wav") == "target"


def test_density_normalization_rescues_sparse_target_domain():
    X, dom, Q, y = _two_domain_vectors()
    pooled = domain_knn_scores(X, None, Q, k=5, density_norm=False, standardize=False)
    density = domain_knn_scores(X, dom, Q, k=5, density_norm=True, standardize=False)
    assert roc_auc_score(y, density) > roc_auc_score(y, pooled) + 0.05
    assert roc_auc_score(y, density) > 0.95


def test_pooled_bank_matches_committed_knn_detector():
    rng = np.random.default_rng(1)
    tr = [log_mel(_clip(rng)) for _ in range(20)]
    te = [log_mel(_clip(rng, knock=i % 2 == 1)) for i in range(8)]
    ref = np.array([KNNDetector(k=5, pooling="mean").fit(tr).score(m) for m in te])
    X = np.stack([clip_vector(m) for m in tr])
    Q = np.stack([clip_vector(m) for m in te])
    ours = domain_knn_scores(X, None, Q, k=5, density_norm=False)
    np.testing.assert_allclose(ours, ref, rtol=1e-3)


def test_domain_knn_validation_and_tiny_banks():
    X, dom, Q, _ = _two_domain_vectors()
    with pytest.raises(ValueError):
        domain_knn_scores(X, dom[:-1], Q)
    with pytest.raises(ValueError):
        domain_knn_scores(X, dom, Q[:, :1])
    # a single-clip target bank still scores (k clamps to 1, no density term)
    s = domain_knn_scores(X[:301], dom[:301], Q, k=5)
    assert s.shape == (len(Q),) and np.isfinite(s).all()


def test_domain_aware_detector_on_log_mel():
    rng = np.random.default_rng(2)
    tr = [log_mel(_clip(rng, f0=120.0)) for _ in range(24)] + [log_mel(_clip(rng, f0=200.0)) for _ in range(4)]
    dom = ["source"] * 24 + ["target"] * 4
    det = DomainAwareKNNDetector(k=3).fit(tr, dom)
    assert det.domain_counts_ == {"source": 24, "target": 4}
    normal = [det.score(log_mel(_clip(rng, f0=f))) for f in (120.0, 200.0) for _ in range(5)]
    anom = [det.score(log_mel(_clip(rng, f0=f, knock=True))) for f in (120.0, 200.0) for _ in range(5)]
    assert roc_auc_score([0] * 10 + [1] * 10, normal + anom) > 0.9
    with pytest.raises(ValueError):
        det.score(np.zeros((10, 7), dtype=np.float32))
    with pytest.raises(RuntimeError):
        DomainAwareKNNDetector().score(tr[0])
    with pytest.raises(ValueError):
        DomainAwareKNNDetector().fit(tr, dom[:-1])
    win = DomainAwareKNNDetector(k=3, pooling="max_window", window_frames=8, hop_frames=4).fit(tr, dom)
    assert np.isfinite(win.score(tr[0]))


def test_chunk_streaming_false_alarms_calibrated_rate():
    rng = np.random.default_rng(3)
    n_clips, per = 60, 9
    clip_means = rng.normal(0, 0.2, (n_clips, 4))
    train_X = clip_means
    train_chunk_X = np.repeat(clip_means, per, axis=0) + rng.normal(0, 1, (n_clips * per, 4))
    train_chunk_clip = np.repeat(np.arange(n_clips), per)
    names = [f"section_00_source_test_{'anomaly' if i >= 20 else 'normal'}_{i:04d}.wav" for i in range(30)]
    tmeans = rng.normal(0, 0.2, (30, 4))
    tmeans[20:] += 6.0
    test_chunk_X = np.repeat(tmeans, per, axis=0) + rng.normal(0, 1, (30 * per, 4))
    test_chunk_clip = np.repeat(np.arange(30), per)
    r = chunk_streaming_false_alarms(train_X, None, train_chunk_X, train_chunk_clip, test_chunk_X, test_chunk_clip,
                                     names, [10.0] * 30, k=5, density_norm=False, quantile=0.99)
    assert r["calibration_chunks"] == n_clips * per
    assert r["normal_chunks_total"] == 20 * per
    assert r["normal_chunk_fpr"] < 0.1
    assert r["false_alarms_per_hour"] == pytest.approx(3600.0 * r["false_alarm_chunks"] / 200.0, abs=1e-3)
    clip_scores = np.asarray(r["streaming_clip_scores"])
    assert clip_scores[20:].min() > np.median(clip_scores[:20])
    with pytest.raises(ValueError):
        chunk_streaming_false_alarms(train_X[:1], None, train_chunk_X[:per], train_chunk_clip[:per], test_chunk_X,
                                     test_chunk_clip, names, [10.0] * 30)


def test_notch_removes_speech_band_only():
    t = np.arange(SR) / SR
    x = (np.sin(2 * np.pi * 1000 * t) + np.sin(2 * np.pi * 5000 * t)).astype(np.float32)
    y = notch_speech_band(x)
    spec = np.abs(np.fft.rfft(y))
    assert spec[1000] < 1e-3 * spec[5000]
    assert spec[5000] == pytest.approx(np.abs(np.fft.rfft(x))[5000], rel=1e-4)
    with pytest.raises(ValueError):
        notch_speech_band(np.zeros((2, 3)))


def test_layer_scan_uses_source_clips_only():
    rng = np.random.default_rng(4)
    n_tr, n_te = 40, 40
    tr = rng.normal(0, 1, (n_tr, 2, 3))
    te = rng.normal(0, 1, (n_te, 2, 3))
    names = [f"section_00_{'source' if i < 20 else 'target'}_test_{'anomaly' if i % 2 else 'normal'}_{i}.wav"
             for i in range(n_te)]
    anom_src = np.array([("_anomaly_" in n and "_source_" in n) for n in names])
    te[anom_src, 1] += 8.0  # only layer 1 separates source anomalies
    dom = ["source"] * 34 + ["target"] * 6
    best, aucs = select_layer_on_source(tr, dom, te, names, k=3)
    assert best == 1 and aucs[1] > aucs[0]
    te2 = te.copy()
    te2[[i for i, n in enumerate(names) if "_target_" in n], 0] += 50.0  # target clips cannot move the choice
    assert select_layer_on_source(tr, dom, te2, names, k=3) == (best, aucs)


def test_embedding_knn_detector_with_logmel_encoder():
    rng = np.random.default_rng(5)
    enc = LogMelStatsEncoder()
    tr = [_clip(rng) for _ in range(16)] + [_clip(rng, f0=200.0) for _ in range(4)]
    dom = ["source"] * 16 + ["target"] * 4
    emb = extract_embeddings(enc, tr[:3], drop_speech_band=True)
    assert emb.shape == (3, 2, 64)
    det = EmbeddingKNNDetector(enc, layer=1, k=3).fit(tr, dom)
    assert det.retained_band_hz_ == [[0.0, 300.0], [3400.0, 8000.0]]
    normal = det.score_batch([_clip(rng) for _ in range(6)])
    anom = det.score_batch([_clip(rng, knock=True) for _ in range(6)])
    assert roc_auc_score([0] * 6 + [1] * 6, np.r_[normal, anom]) > 0.9
    with pytest.raises(ValueError):
        EmbeddingKNNDetector(enc).fit(tr, None)
    pooled = EmbeddingKNNDetector(enc, domain_aware=False, drop_speech_band=False).fit(tr)
    assert pooled.retained_band_hz_ == [[0.0, 8000.0]] and np.isfinite(pooled.score(tr[0]))
    with pytest.raises(RuntimeError):
        EmbeddingKNNDetector(enc).score(tr[0])


def test_beats_encoder_layer_hooks_with_stub_checkpoint(tmp_path: Path, monkeypatch):
    torch = pytest.importorskip("torch")
    nn = torch.nn

    class BEATsConfig:
        def __init__(self, cfg):
            self.dim, self.layers = int(cfg["dim"]), int(cfg["layers"])

    class _Layer(nn.Module):
        def __init__(self, dim):
            super().__init__()
            self.lin = nn.Linear(dim, dim)

        def forward(self, x):
            return torch.tanh(self.lin(x)), None

    class _Encoder(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.layers = nn.ModuleList([_Layer(cfg.dim) for _ in range(cfg.layers)])

    class BEATs(nn.Module):
        def __init__(self, cfg):
            super().__init__()
            self.proj = nn.Linear(160, cfg.dim)
            self.encoder = _Encoder(cfg)

        def extract_features(self, source, padding_mask=None):
            frames = source[:, : source.shape[1] // 160 * 160].reshape(source.shape[0], -1, 160)
            x = self.proj(frames).transpose(0, 1)  # (T, B, C)
            for layer in self.encoder.layers:
                x, _ = layer(x)
            return x.transpose(0, 1), padding_mask

    stub = types.ModuleType("stub_beats")
    stub.BEATs, stub.BEATsConfig = BEATs, BEATsConfig
    monkeypatch.setitem(sys.modules, "stub_beats", stub)
    torch.manual_seed(0)
    cfg = {"dim": 8, "layers": 3}
    ckpt = tmp_path / "stub.pt"
    torch.save({"cfg": cfg, "model": BEATs(BEATsConfig(cfg)).state_dict()}, ckpt)

    rng = np.random.default_rng(6)
    tr = [_clip(rng, seconds=0.5) for _ in range(10)]
    det = BEATsKNNDetector(ckpt, layer=2, k=3, module="stub_beats").fit(tr, ["source"] * 8 + ["target"] * 2)
    assert det.encoder.n_layers == 3
    assert det.encoder.embed(tr[0]).shape == (3, 8)
    assert np.isfinite(det.score(tr[0]))


def _write_fake_machine(root: Path, machine: str, rng, *, n_src=12, n_tgt=4, n_test_each=4, seconds=1.0):
    for split in ("train", "test"):
        (root / machine / split).mkdir(parents=True, exist_ok=True)
    for i in range(n_src + n_tgt):
        dom = "source" if i < n_src else "target"
        x = _clip(rng, f0=120.0 if dom == "source" else 210.0, seconds=seconds)
        wavfile.write(root / machine / "train" / f"section_00_{dom}_train_normal_{i:04d}_a.wav", SR, x)
    i = 0
    for dom, f0 in (("source", 120.0), ("target", 210.0)):
        for lab in ("normal", "anomaly"):
            for _ in range(n_test_each):
                x = _clip(rng, f0=f0, knock=lab == "anomaly", seconds=seconds)
                wavfile.write(root / machine / "test" / f"section_00_{dom}_test_{lab}_{i:04d}_a.wav", SR, x)
                i += 1


def test_benchmark_and_extraction_scripts_end_to_end(tmp_path: Path):
    rng = np.random.default_rng(7)
    data = tmp_path / "dcase"
    for m in ("fan", "valve"):
        _write_fake_machine(data, m, rng)
    bench = _load_script("benchmark_domain_knn")
    out = tmp_path / "logmel.json"
    assert bench.main(["--data", str(data), "--machines", "fan", "valve", "--k", "3", "--bootstrap", "20",
                       "--streaming-machines", "valve", "--streaming-window-s", "0.5", "--streaming-hop-s", "0.25",
                       "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    for mode in ("fullband", "speech_dropped"):
        for arm in ("pooled", "domain_raw", "domain_density"):
            blk = res[mode][arm]
            lo, hi = blk["hmean_bootstrap_95_ci"]
            assert 0.0 <= lo <= hi <= 1.0 and set(blk["per_machine"]) == {"fan", "valve"}
            assert res[mode]["streaming"]["valve"][arm]["calibration_mode"] == "oof_chunk_conformal"
        assert res[mode]["train_counts"]["fan"] == {"n_train_source": 12, "n_train_target": 4, "n_test": 16}

    extract = _load_script("extract_beats_embeddings")
    emb = tmp_path / "emb"
    assert extract.main(["--encoder", "logmel_stats", "--data", str(data), "--machines", "fan", "valve",
                         "--chunk-machines", "valve", "--chunk-window-s", "0.5", "--chunk-hop-s", "0.25",
                         "--out", str(emb)]) == 0
    z = np.load(emb / "notched" / "valve.npz", allow_pickle=False)
    assert z["train_X"].shape == (16, 2, 64) and z["train_chunk_X"].shape[1:] == (2, 64)
    out2 = tmp_path / "emb.json"
    assert bench.main(["--embeddings", str(emb), "--machines", "fan", "valve", "--k", "3", "--bootstrap", "20",
                       "--out", str(out2)]) == 0
    res2 = json.loads(out2.read_text())
    assert set(res2) >= {"fullband", "notched"}
    assert res2["notched"]["layer_selection"]["fan"]["selected_layer"] in (0, 1)
    assert "false_alarms_per_hour" in res2["notched"]["streaming"]["valve"]["domain_density"]
    assert bench.main(["--embeddings", str(tmp_path / "missing"), "--out", str(tmp_path / "x.json")]) == 1
