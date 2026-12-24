"""Fan below-chance diagnostics (#49): helper unit tests, a synthetic end-to-end run, and receipt checks."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from scipy.stats import hmean

from acoustic.features import MEL_EDGES_HZ, SR, speech_band_mask

REPO_ROOT = Path(__file__).resolve().parents[1]
RECEIPT = REPO_ROOT / "results" / "dcase2023_fan_diagnostics.json"
CPU_RESULTS = REPO_ROOT / "results" / "dcase2023_cpu.json"


def _load_script():
    spec = importlib.util.spec_from_file_location("diagnose_fan", REPO_ROOT / "scripts" / "diagnose_fan.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


diag = _load_script()


def test_parse_attributes_from_dcase_file_names():
    assert diag.parse_attributes("section_00_source_test_anomaly_0000_m-n_X.wav") == {"m-n": "X"}
    assert diag.parse_attributes("section_00_target_train_normal_0003_vel_8_loc_A.wav") == {"vel": "8", "loc": "A"}
    assert diag.parse_attributes("section_00_source_train_normal_0001_a.wav") == {"_": "a"}
    assert diag.parse_attributes("noise.wav") == {}
    assert diag.attribute_key("section_00_source_test_normal_0001_m-n_W.wav") == "m-n=W"
    assert diag.attribute_key("noise.wav") == "none"


def test_single_feature_aucs_directions_and_label_free_deviation():
    names = [f"section_00_{d}_test_{c}_{i:04d}_x.wav" for d in ("source", "target")
             for i, c in enumerate(["normal"] * 4 + ["anomaly"] * 4)]
    # Source: anomalies louder. Target: anomalies quieter. Normals sit at the training mean.
    x = np.array([0, 0.1, -0.1, 0.05, 2, 3, 4, 5, 0, 0.1, -0.1, 0.05, -2, -3, -4, -5], dtype=float)
    r = diag.single_feature_aucs(names, x, mu=0.0, sd=1.0)
    assert r["auc_source_pos"] == 1.0 and r["auc_source_neg"] == 0.0
    assert r["auc_target_pos"] == 0.0 and r["auc_target_neg"] == 1.0
    assert r["auc_source_abs_dev"] == 1.0 and r["auc_target_abs_dev"] == 1.0


def test_contiguous_ranges_and_kill_check():
    rows = [{"band": b, "edges_hz": [10.0 * b, 10.0 * b + 20], "retained_when_speech_dropped": b < 3,
             "auc_source_pos": v, "auc_source_neg": 1 - v, "auc_source_abs_dev": 0.5}
            for b, v in enumerate([0.7, 0.65, 0.4, 0.61, 0.62, 0.3])]
    ranges = diag.contiguous_ranges(rows, lambda r: r["auc_source_pos"], 0.6)
    assert [r["bands"] for r in ranges] == [[0, 1], [3, 4], [5, 5]][:2]
    assert ranges[0]["all_retained_when_speech_dropped"] and not ranges[1]["all_retained_when_speech_dropped"]
    either = diag.contiguous_ranges(rows, lambda r: max(r["auc_source_pos"], r["auc_source_neg"]), 0.6)
    assert [r["bands"] for r in either] == [[0, 5]]
    res = {"fullband": {"per_band": rows}, "speech_dropped": {"per_band": rows[:3]}}
    crit = diag.kill_check(res)
    assert crit["best_retained_band_source_auc"] == 0.7 and crit["band"] == 0
    assert crit["reaches_success_threshold"] and not crit["kill_criterion_met"]
    weak = [dict(r, auc_source_pos=0.52, auc_source_neg=0.48) for r in rows]
    crit = diag.kill_check({"fullband": {"per_band": weak}, "speech_dropped": {"per_band": weak[:3]}})
    assert crit["kill_criterion_met"] and not crit["reaches_success_threshold"]


def test_low_band_ids_are_the_retained_block_below_300_hz():
    ids = diag.low_band_ids()
    assert ids.tolist() == [0, 1, 2, 3, 4, 5, 6]
    assert speech_band_mask()[ids].all() and (MEL_EDGES_HZ[ids, 1] <= 255.0).all()


def test_low_band_level_score_is_one_sided():
    rng = np.random.default_rng(0)
    train = [rng.normal(0, 1, (20, 64)) for _ in range(30)]
    louder = np.zeros((20, 64))
    louder[:, :7] += 5.0
    quieter = -louder
    s = diag.low_band_level_scores(train, [louder, np.zeros((20, 64)), quieter], np.arange(7))
    assert s[0] > s[1] > s[2]


def test_attribute_breakdown_reports_counts_and_neighbor_agreement():
    rng = np.random.default_rng(1)
    tr_names = [f"section_00_source_train_normal_{i:04d}_m-n_{'W' if i % 2 else 'X'}.wav" for i in range(40)]
    # Attributes differ on five dimensions; anomalies shift only the last one.
    tr_X = np.array([[0.0] * 5 + [0.0] if "_W" in n else [10.0] * 5 + [0.0] for n in tr_names])
    tr_X = tr_X + rng.normal(0, 0.3, tr_X.shape)
    te_names, te_X = [], []
    for d in ("source", "target"):
        for c, off in (("normal", 0.0), ("anomaly", 1.0)):
            for a, base in (("W", 0.0), ("X", 10.0)):
                for j in range(3):
                    te_names.append(f"section_00_{d}_test_{c}_{len(te_names):04d}_m-n_{a}.wav")
                    te_X.append(np.array([base] * 5 + [off]) + rng.normal(0, 0.3, 6))
    out = diag.attribute_breakdown(tr_X, tr_names, np.array(te_X), te_names, k=3)
    assert out["attribute_counts_train"] == {"m-n=W": 20, "m-n=X": 20}
    w = out["per_attribute"]["m-n=W"]
    assert w["domain"] == "mixed" and w["n_test_normal"] == 6 and w["n_test_anomaly"] == 6
    assert w["pooled_knn_auc_within_attribute"] >= 0.8
    assert w["pooled_knn_neighbors_sharing_attribute"] == 1.0
    assert out["pooled_knn_auc_source"] >= 0.8


def _write_machine(root: Path, machine: str, rng):
    for split in ("train", "test"):
        (root / machine / split).mkdir(parents=True, exist_ok=True)
    t = np.arange(SR) / SR

    def clip(gain):
        return (gain * np.sin(2 * np.pi * 150 * t) + 0.05 * rng.standard_normal(SR)).astype(np.float32)

    for i in range(16):
        dom, att = ("source", "W" if i % 2 else "X") if i < 12 else ("target", "Y")
        wavfile.write(root / machine / "train" / f"section_00_{dom}_train_normal_{i:04d}_m-n_{att}.wav", SR,
                      clip(0.3 * (1 + 0.05 * rng.standard_normal())))
    i = 0
    for dom, att in (("source", "X"), ("target", "Y")):
        for lab, gain in (("normal", 0.3), ("anomaly", 0.9)):
            for _ in range(4):
                wavfile.write(root / machine / "test" / f"section_00_{dom}_test_{lab}_{i:04d}_m-n_{att}.wav", SR,
                              clip(gain))
                i += 1


def test_diagnose_script_end_to_end_with_low_band_rescore(tmp_path: Path):
    rng = np.random.default_rng(3)
    data = tmp_path / "dcase"
    for m in ("fan", "valve"):
        _write_machine(data, m, rng)
    cpu = tmp_path / "cpu.json"
    cpu.write_text(json.dumps({"rows": [
        {"machine": "valve", "detector": "gaussian", "drop_speech_band": True,
         "auc_source": 0.7, "auc_target": 0.6, "pauc": 0.5}]}))
    out = tmp_path / "fan.json"
    assert diag.main(["--data", str(data), "--k", "3", "--rescore-machines", "fan", "valve",
                      "--cpu-results", str(cpu), "--out", str(out)]) == 0
    res = json.loads(out.read_text())
    assert len(res["fullband"]["per_band"]) == 64
    assert len(res["speech_dropped"]["per_band"]) == int(speech_band_mask().sum())
    assert all(r["retained_when_speech_dropped"] for r in res["speech_dropped"]["per_band"])
    band4 = res["speech_dropped"]["per_band"][4]
    assert band4["band"] == 4 and band4["auc_source_pos"] == 1.0
    assert band4["mean_db"]["test_source_anomaly"] > band4["mean_db"]["test_source_normal"]
    assert res["criteria"]["reaches_success_threshold"]
    rs = res["low_band_rescore"]
    assert rs["per_machine"]["fan"]["auc_source"] == 1.0
    assert rs["hmean_low_band_on_fan_gaussian_elsewhere"] == pytest.approx(
        hmean([1.0, 1.0, rs["per_machine"]["fan"]["pauc"], 0.7, 0.6, 0.5]), abs=1e-4)
    assert "convnext_ablation" not in res
    assert diag.main(["--data", str(tmp_path / "missing"), "--out", str(tmp_path / "x.json")]) == 1


# ---- committed receipt (skipped until results/dcase2023_fan_diagnostics.json exists) ----

@pytest.fixture(scope="module")
def receipt() -> dict:
    if not RECEIPT.exists():
        pytest.skip("results/dcase2023_fan_diagnostics.json not committed")
    return json.loads(RECEIPT.read_text(encoding="utf-8"))


def test_receipt_pooled_knn_matches_committed_cpu_rows(receipt: dict):
    rows = json.loads(CPU_RESULTS.read_text(encoding="utf-8"))["rows"]
    for mode, drop in (("fullband", False), ("speech_dropped", True)):
        knn = next(r for r in rows if r["machine"] == receipt["machine"] and r["detector"] == "knn"
                   and r["drop_speech_band"] is drop)
        att = receipt[mode]["attributes"]
        assert att["pooled_knn_auc_source"] == knn["auc_source"]
        assert att["pooled_knn_auc_target"] == knn["auc_target"]


def test_receipt_band_tables_and_criteria_are_consistent(receipt: dict):
    mask = speech_band_mask()
    assert [r["band"] for r in receipt["fullband"]["per_band"]] == list(range(64))
    assert [r["band"] for r in receipt["speech_dropped"]["per_band"]] == np.flatnonzero(mask).tolist()
    for mode in ("fullband", "speech_dropped"):
        for r in receipt[mode]["per_band"]:
            assert r["retained_when_speech_dropped"] is bool(mask[r["band"]])
            assert r["auc_source_pos"] + r["auc_source_neg"] == pytest.approx(1.0, abs=2e-4)
    assert receipt["criteria"] == diag.kill_check(receipt)


def test_receipt_low_band_rescore_hmean(receipt: dict):
    if "low_band_rescore" not in receipt:
        assert not receipt["criteria"]["reaches_success_threshold"]
        return
    rs = receipt["low_band_rescore"]
    rows = json.loads(CPU_RESULTS.read_text(encoding="utf-8"))["rows"]
    gauss = {r["machine"]: r for r in rows if r["detector"] == "gaussian" and r["drop_speech_band"]}
    keys = ("auc_source", "auc_target", "pauc")
    mixed = [rs["per_machine"][m][k] if m == receipt["machine"] else gauss[m][k] for m in rs["per_machine"]
             for k in keys]
    assert rs[f"hmean_low_band_on_{receipt['machine']}_gaussian_elsewhere"] == pytest.approx(hmean(mixed), abs=1e-4)
    allm = [v[k] for v in rs["per_machine"].values() for k in keys]
    assert rs["hmean_low_band_all_machines"] == pytest.approx(hmean(allm), abs=1e-4)
