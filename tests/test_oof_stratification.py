"""Regression tests for issue #48: OOF calibration folds must not isolate all target-domain clips in one fold."""

import numpy as np

from acoustic.domain_knn import chunk_streaming_false_alarms


def test_domain_knn_oof_folds_keep_target_reference_available():
    rng = np.random.default_rng(0)
    n_src, n_tgt = 90, 10
    d = 16
    x_src = rng.normal(0.0, 0.2, size=(n_src, d))
    x_tgt = rng.normal(5.0, 0.2, size=(n_tgt, d))
    X = np.vstack([x_src, x_tgt])
    domains = ["source"] * n_src + ["target"] * n_tgt

    # 2 chunks per clip
    CX = np.repeat(X, 2, axis=0) + rng.normal(0.0, 0.05, size=(2 * len(X), d))
    c_clip = np.repeat(np.arange(len(X)), 2)

    # Test on target normal clips
    TX = x_tgt + rng.normal(0.0, 0.05, size=(n_tgt, d))
    t_clip = np.arange(n_tgt)
    test_names = [f"section_00_target_test_normal_{i:04d}.wav" for i in range(n_tgt)]
    test_durs = [10.0] * n_tgt

    res = chunk_streaming_false_alarms(
        X, domains, CX, c_clip, TX, t_clip, test_names, test_durs, k=3, n_folds=10, quantile=0.95
    )
    # With stratified folds, every target clip has target neighbors during OOF calibration,
    # so threshold stays near the within-cluster distance (< 3.0) rather than jumping to cross-cluster distance (~20.0).
    thr_key = next(k for k in res if "threshold" in k or k == "thr")
    assert res[thr_key] < 3.0
