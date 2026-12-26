"""Consistency checks for the archived log-mel domain-wise kNN receipt (#50).

Skipped until ``results/dcase2023_domain_knn.json`` is present.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from scipy.stats import hmean

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT = REPO_ROOT / "results" / "dcase2023_domain_knn.json"
CPU_RESULTS = REPO_ROOT / "results" / "dcase2023_cpu.json"
README = REPO_ROOT / "README.md"
ARMS = ("pooled", "domain_raw", "domain_density")
MODES = {"fullband": False, "speech_dropped": True}
KEYS = ("auc_source", "auc_target", "pauc")


@pytest.fixture(scope="module")
def receipt() -> dict:
    if not RECEIPT.exists():
        pytest.skip("results/dcase2023_domain_knn.json not committed")
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def cpu() -> dict:
    return json.loads(CPU_RESULTS.read_text(encoding="utf-8"))


def test_receipt_is_full_logmel_run(receipt: dict):
    assert receipt["features"] == "logmel_mean_std"
    assert receipt["k"] == 5 and receipt["bootstrap_samples"] == 1000
    for mode in MODES:
        assert set(receipt[mode]["train_counts"]) == {"fan", "valve", "bearing"}
        for counts in receipt[mode]["train_counts"].values():
            assert counts == {"n_train_source": 990, "n_train_target": 10, "n_test": 200}


@pytest.mark.parametrize("mode", list(MODES))
def test_pooled_arm_matches_committed_knn_rows(receipt: dict, cpu: dict, mode: str):
    rows = {r["machine"]: r for r in cpu["rows"]
            if r["detector"] == "knn" and r["drop_speech_band"] is MODES[mode]}
    pooled = receipt[mode]["pooled"]
    assert set(pooled["per_machine"]) == set(rows)
    for m, r in pooled["per_machine"].items():
        for k in KEYS:
            assert round(r[k], 4) == round(rows[m][k], 4), (mode, m, k)
    summary = next(s for s in cpu["summary"] if s["detector"] == "knn" and s["drop_speech_band"] is MODES[mode])
    assert pooled["hmean"] == summary["hmean_all"]


@pytest.mark.parametrize("mode", list(MODES))
def test_arm_summaries_are_consistent(receipt: dict, mode: str):
    for arm in ARMS:
        blk = receipt[mode][arm]
        pm = blk["per_machine"]
        assert blk["hmean"] == pytest.approx(hmean([v[k] for v in pm.values() for k in KEYS]), abs=1e-4)
        lo, hi = blk["hmean_bootstrap_95_ci"]
        assert 0.0 < lo <= hi < 1.0
        assert blk["machines_with_target_auc_below_0_5"] == [m for m in pm if pm[m]["auc_target"] < 0.5]


def test_valve_streaming_rows(receipt: dict, cpu: dict):
    for mode in MODES:
        s = receipt[mode]["streaming"]["valve"]
        for arm in ARMS:
            r = s[arm]
            assert r["calibration_mode"] == "oof_chunk_conformal"
            assert r["calibration_chunks"] == 9000 and r["normal_chunks_total"] == 900
            assert r["normal_chunk_fpr"] == round(r["false_alarm_chunks"] / 900, 4)
            # 100 normal test clips x 10 s = 1000 s of normal stream
            assert r["false_alarms_per_hour"] == pytest.approx(3600.0 * r["false_alarm_chunks"] / 1000.0, abs=1e-3)
        # Domain banks must calibrate their own threshold rather than reuse the pooled one.
        assert s["domain_raw"]["streaming_threshold"] != s["pooled"]["streaming_threshold"]
    # Pooled speech-dropped valve row reproduces the committed `knn` streaming row (7 / 900, 25.2 / h).
    pooled = receipt["speech_dropped"]["streaming"]["valve"]["pooled"]
    assert (pooled["false_alarm_chunks"], pooled["false_alarms_per_hour"]) == (7, 25.2)


def test_readme_cites_receipt_numbers(receipt: dict):
    text = README.read_text(encoding="utf-8")
    assert "results/dcase2023_domain_knn.json" in text
    assert "No DCASE numbers for these arms are committed yet" not in text
    for mode in MODES:
        for arm in ARMS:
            blk = receipt[mode][arm]
            lo, hi = blk["hmean_bootstrap_95_ci"]
            assert f"{blk['hmean']:.4f}" in text and f"{lo:.4f}, {hi:.4f}" in text, (mode, arm)
