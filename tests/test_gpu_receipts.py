"""Offline structure and consistency checks for the archived GPU result receipts (stdlib json only)."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
DCASE_RECEIPT = REPO_ROOT / "results" / "dcase2023_convnext_gpu.json"
WLP_RECEIPT = REPO_ROOT / "results" / "wlp_neural_gpu.json"

HARDWARE_KEYS = {
    "device",
    "gpu_name",
    "cpu",
    "omp_num_threads",
    "slurm_job_id",
    "wall_time_s",
    "peak_vram_mb",
}
METRIC_KEYS = ("P_exact", "R_exact", "F1_exact", "P_overlap", "R_overlap", "F1_overlap")
CORE_LABELS = ("Amount", "Temperature", "Time", "Speed")
# Stored means/stds are rounded to 4 decimals from unrounded per-seed values
TOL = 1e-4 + 1e-9


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_mean_std(stored: dict, vals: list) -> None:
    assert set(stored) == {"mean", "std"}
    assert abs(stored["mean"] - statistics.mean(vals)) <= TOL
    assert abs(stored["std"] - statistics.stdev(vals)) <= TOL


@pytest.fixture(scope="module")
def dcase() -> dict:
    return _load(DCASE_RECEIPT)


@pytest.fixture(scope="module")
def wlp() -> dict:
    return _load(WLP_RECEIPT)


@pytest.mark.parametrize("path", [DCASE_RECEIPT, WLP_RECEIPT])
def test_receipt_hardware_block_is_real_gpu_run(path: Path) -> None:
    report = _load(path)
    assert report["smoke"] is False
    hw = report["hardware"]
    assert set(hw) == HARDWARE_KEYS
    assert hw["device"].startswith("cuda")
    assert hw["gpu_name"]
    assert "hostname" not in hw


def test_dcase_receipt_structure(dcase: dict) -> None:
    assert dcase["schema"] == "lab-ears/dcase2023-convnext-gpu-benchmark/v1"
    assert set(dcase) == {
        "schema",
        "dataset",
        "smoke",
        "speech_band_filter_mode",
        "retained_bands_hz_when_dropped",
        "hardware",
        "frontend_throughput_benchmark",
        "hyperparameters",
        "aggregated_rows",
        "seed_rows",
        "summary",
        "cpu_baseline_summary_reference",
    }
    seeds = dcase["hyperparameters"]["seeds"]
    assert seeds == [0, 1, 2]
    machines = {r["machine"] for r in dcase["aggregated_rows"]}
    assert machines == {"fan", "valve", "bearing"}
    assert len(dcase["aggregated_rows"]) == 2 * len(machines)
    assert len(dcase["seed_rows"]) == 2 * len(machines) * len(seeds)
    assert [s["drop_speech_band"] for s in dcase["summary"]] == [False, True]


def test_dcase_aggregates_match_seed_rows(dcase: dict) -> None:
    for agg in dcase["aggregated_rows"]:
        sub = [
            r
            for r in dcase["seed_rows"]
            if r["machine"] == agg["machine"] and r["drop_speech_band"] == agg["drop_speech_band"]
        ]
        assert agg["n_seeds"] == len(sub) == 3
        for k in ("auc_source", "auc_target", "pauc"):
            _assert_mean_std(agg[k], [r[k] for r in sub])


def test_dcase_hmean_summary_matches_seed_rows(dcase: dict) -> None:
    seeds = dcase["hyperparameters"]["seeds"]
    for summ in dcase["summary"]:
        assert len(summ["seed_hmeans"]) == len(seeds)
        _assert_mean_std(summ["hmean_all"], summ["seed_hmeans"])
        for sd, stored in zip(seeds, summ["seed_hmeans"]):
            vals = [
                max(float(r[k]), 1e-6)
                for r in dcase["seed_rows"]
                if r["seed"] == sd and r["drop_speech_band"] == summ["drop_speech_band"]
                for k in ("auc_source", "auc_target", "pauc")
            ]
            assert len(vals) == 9
            assert abs(statistics.harmonic_mean(vals) - stored) <= TOL


def test_wlp_receipt_structure(wlp: dict) -> None:
    assert wlp["schema"] == "lab-ears/wlp-neural-gpu-benchmark/v1"
    assert set(wlp) == {
        "schema",
        "dataset",
        "smoke",
        "zero_leakage_protocol",
        "hardware",
        "inference_throughput_benchmark",
        "hyperparameters",
        "dev_hyperparameter_search",
        "scibert_bioes_crf_summary",
        "scibert_bioes_crf_seeds",
        "external_transfer_summary",
        "linear_pa2_test_reference",
        "rule_based_test_reference",
    }
    assert wlp["hyperparameters"]["seeds"] == [0, 1, 2]
    assert [r["seed"] for r in wlp["scibert_bioes_crf_seeds"]] == [0, 1, 2]
    assert set(wlp["scibert_bioes_crf_summary"]) == {"train", "dev", "test", "pooled_622"}
    # The selected hyperparameters are the best dev candidate
    best = max(wlp["dev_hyperparameter_search"], key=lambda c: c["dev_micro_f1_exact"])
    assert best["encoder_lr"] == wlp["hyperparameters"]["encoder_lr"]
    assert best["fn_margin"] == wlp["hyperparameters"]["fn_margin"]


@pytest.mark.parametrize("split", ["train", "dev", "test", "pooled_622"])
def test_wlp_summary_matches_seed_runs(wlp: dict, split: str) -> None:
    runs = [r["splits"][split] for r in wlp["scibert_bioes_crf_seeds"]]
    summ = wlp["scibert_bioes_crf_summary"][split]
    assert summ["protocols"] == runs[0]["protocols"]
    assert summ["micro"]["gold"] == runs[0]["micro"]["gold"]
    for k in METRIC_KEYS:
        _assert_mean_std(summ["micro"][k], [r["micro"][k] for r in runs])
        for lbl in CORE_LABELS:
            _assert_mean_std(summ["metrics"][lbl][k], [r["metrics"][lbl][k] for r in runs])
    if "unseen_text_micro_f1_exact" in summ:
        _assert_mean_std(
            summ["unseen_text_micro_f1_exact"], [r["unseen_text_micro_f1_exact"] for r in runs]
        )


def test_wlp_external_transfer_matches_seed_runs(wlp: dict) -> None:
    for idx, agg in enumerate(wlp["external_transfer_summary"]):
        items = [r["external_transfer"][idx] for r in wlp["scibert_bioes_crf_seeds"]]
        assert {it["dataset_id"] for it in items} == {agg["dataset_id"]}
        for k in ("cross_extractor_f1_exact", "cross_extractor_f1_overlap", "learned_total_spans"):
            _assert_mean_std(agg[k], [it[k] for it in items])


def test_readme_quotes_gpu_receipt_headlines(dcase: dict, wlp: dict) -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    assert "results/dcase2023_convnext_gpu.json" in readme
    assert "results/wlp_neural_gpu.json" in readme
    for summ in dcase["summary"]:
        h = summ["hmean_all"]
        assert f"{h['mean']} ± {h['std']}" in readme
    for agg in dcase["aggregated_rows"]:
        for k in ("auc_source", "auc_target", "pauc"):
            assert f"{agg[k]['mean']} ± {agg[k]['std']}" in readme
    test_micro = wlp["scibert_bioes_crf_summary"]["test"]["micro"]
    for k in ("F1_exact", "F1_overlap"):
        assert f"{test_micro[k]['mean']} ± {test_micro[k]['std']}" in readme
    for run in wlp["scibert_bioes_crf_seeds"]:
        assert f"`{run['splits']['test']['micro']['F1_exact']}`" in readme
