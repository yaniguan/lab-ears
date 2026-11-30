"""GPU training & 3-seed DCASE 2023 Task 2 benchmark for `MultiResSpectralConvNeXtDetector`.

Evaluates `MultiResSpectralConvNeXtDetector` across `fan`, `valve`, and `bearing` (`1,000` normal
training clips + `200` test clips per machine) under both fullband (`drop_speech_band=False`) and
strict speech-band privacy excision (`drop_speech_band=True`, `300-3400 Hz` pre-STFT notch +
per-resolution Hann-skirt zeroing), plus window-matched `2.0 s` causal streaming conformal
calibration (`oof_chunk_conformal`, `window_s=2.0, hop_s=1.0, quantile=0.99`) across 3 seeds
(`0, 1, 2`).

Usage:
    python scripts/train_dcase_gpu.py \\
        --data data/dcase2023 \\
        --machines fan valve bearing \\
        --seeds 0 1 2 \\
        --streaming-window-s 2.0 \\
        --out results/dcase2023_convnext_gpu.json
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.io import wavfile
from scipy.stats import hmean

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from acoustic.detect import calibrate_streaming_with_mode  # noqa: E402
from acoustic.evaluate import _validate_machine_dirs, metrics as dcase_metrics  # noqa: E402
from acoustic.features import SR, load_wav, slice_wav_chunks  # noqa: E402
from acoustic.spectral_convnext import (  # noqa: E402
    MultiResSpectralConvNeXtDetector,
    batched_multi_res_featurize,
    benchmark_multires_featurize_throughput,
    load_or_compute_multires_features,
    multi_res_featurize,
)


def _create_synthetic_dcase_fixture(root: Path, machines: Sequence[str]) -> Path:
    """Create a tiny self-contained DCASE directory when `data/dcase2023` is absent in `--smoke`."""
    rng = np.random.default_rng(2026)
    seconds = 2.5
    t = np.arange(int(SR * seconds)) / float(SR)

    for m_idx, m in enumerate(machines):
        tr_dir = root / m / "train"
        te_dir = root / m / "test"
        tr_dir.mkdir(parents=True, exist_ok=True)
        te_dir.mkdir(parents=True, exist_ok=True)
        base_f0 = 110.0 + 25.0 * m_idx

        def _synth(is_target: bool, is_anom: bool) -> np.ndarray:
            f0 = (base_f0 + (18.0 if is_target else 0.0)) * (1.0 + 0.01 * rng.standard_normal())
            sig = 0.35 * np.sin(2.0 * np.pi * f0 * t) + 0.15 * np.sin(4.0 * np.pi * f0 * t)
            sig = sig + 0.02 * rng.standard_normal(len(t))
            if is_anom:
                # High-band (> 4.2 kHz) transient bursts + sub-240 Hz harmonic shift
                sig += 0.25 * np.sin(2.0 * np.pi * 195.0 * t)
                for c_s in (0.4, 1.1, 1.8):
                    i0 = int(c_s * SR)
                    n_c = min(256, len(t) - i0)
                    sig[i0 : i0 + n_c] += (
                        0.55
                        * np.sin(2.0 * np.pi * 5200.0 * np.arange(n_c) / SR)
                        * np.exp(-np.arange(n_c) / 48.0)
                    )
            return np.clip(sig, -0.99, 0.99).astype(np.float32)

        for i in range(6):
            dom = "target" if i >= 4 else "source"
            wavfile.write(tr_dir / f"section_00_{dom}_train_normal_{i:04d}.wav", SR, _synth(dom == "target", False))
        te_specs = [
            ("section_00_source_test_normal_0000.wav", False, False),
            ("section_00_source_test_normal_0001.wav", False, False),
            ("section_00_source_test_anomaly_0002.wav", False, True),
            ("section_00_source_test_anomaly_0003.wav", False, True),
            ("section_00_target_test_normal_0004.wav", True, False),
            ("section_00_target_test_normal_0005.wav", True, False),
            ("section_00_target_test_anomaly_0006.wav", True, True),
            ("section_00_target_test_anomaly_0007.wav", True, True),
        ]
        for fname, is_tgt, is_anom in te_specs:
            wavfile.write(te_dir / fname, SR, _synth(is_tgt, is_anom))
    return root


def _select_balanced_smoke_subset(
    train_paths: Sequence[Path],
    test_paths: Sequence[Path],
) -> Tuple[List[Path], List[Path]]:
    src_tr = [p for p in train_paths if "_source_" in p.name][:6]
    tgt_tr = [p for p in train_paths if "_target_" in p.name][:4]
    tr_sel = src_tr + tgt_tr if (src_tr and tgt_tr) else list(train_paths[:8])

    buckets: List[List[Path]] = [
        [p for p in test_paths if "_source_" in p.name and "_normal_" in p.name][:2],
        [p for p in test_paths if "_source_" in p.name and "_anomaly_" in p.name][:2],
        [p for p in test_paths if "_target_" in p.name and "_normal_" in p.name][:2],
        [p for p in test_paths if "_target_" in p.name and "_anomaly_" in p.name][:2],
    ]
    te_sel = [p for b in buckets for p in b]
    return tr_sel, te_sel


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    m = statistics.mean(vals) if vals else 0.0
    sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": round(float(m), 4), "std": round(float(sd), 4)}


def _evaluate_streaming_batched(
    det: MultiResSpectralConvNeXtDetector,
    tr_feats: Sequence[np.ndarray],
    tr_chunk_feats: Sequence[Sequence[np.ndarray]],
    test_paths: Sequence[Path],
    test_wavs: Sequence[np.ndarray],
    te_chunk_feats: Sequence[Sequence[np.ndarray]],
    *,
    drop_speech_band: bool,
    window_s: float,
    hop_s: float,
    quantile: float,
) -> Dict[str, Any]:
    thr, cal_mode = calibrate_streaming_with_mode(
        det,
        window_s=window_s,
        hop_s=hop_s,
        quantile=quantile,
        drop_speech_band=drop_speech_band,
        train_mels=tr_feats,
        train_chunk_mels=tr_chunk_feats,
        sr=SR,
    )

    win_n = max(1, int(round(window_s * SR)))
    hop_n = max(1, int(round(hop_s * SR)))

    flat_te_chunks: List[np.ndarray] = []
    clip_offsets: List[Tuple[int, int]] = []
    for cms in te_chunk_feats:
        s0 = len(flat_te_chunks)
        flat_te_chunks.extend(cms)
        clip_offsets.append((s0, len(flat_te_chunks)))

    all_chunk_scores = det.score_batch(flat_te_chunks)

    # Measure single-chunk end-to-end latency (featurize + score) on up to 30 chunks
    chunk_lats: List[float] = []
    for wav in test_wavs[:10]:
        for ch in slice_wav_chunks(wav, window_s, hop_s, sr=SR)[:3]:
            t0 = time.perf_counter()
            det.score(multi_res_featurize(ch, drop_speech_band=drop_speech_band))
            chunk_lats.append(1000.0 * (time.perf_counter() - t0))

    first_flags_s: List[float] = []
    false_alarm_chunks = 0
    normal_chunks_total = 0
    normal_duration_s = 0.0
    stream_clip_scores: List[float] = []

    for p, wav, (s0, s1) in zip(test_paths, test_wavs, clip_offsets):
        is_anom = "_anomaly_" in p.name
        if wav.size <= win_n:
            starts = [0]
        else:
            starts = list(range(0, wav.size - win_n + 1, hop_n))
            if starts[-1] != wav.size - win_n:
                starts.append(wav.size - win_n)

        c_scores = all_chunk_scores[s0:s1]
        first_flag_s: Optional[float] = None
        for s_idx, sc in zip(starts, c_scores):
            end_time_s = float(min(wav.size, s_idx + win_n)) / float(SR)
            if not is_anom:
                normal_chunks_total += 1
            if sc > thr:
                if is_anom and first_flag_s is None:
                    first_flag_s = end_time_s
                elif not is_anom:
                    false_alarm_chunks += 1

        if is_anom and first_flag_s is not None:
            first_flags_s.append(first_flag_s)
        if not is_anom:
            normal_duration_s += float(wav.size) / float(SR)
        stream_clip_scores.append(float(max(c_scores)))

    s_metrics = dcase_metrics([p.name for p in test_paths], stream_clip_scores)
    fa_per_hour = (
        round(3600.0 * float(false_alarm_chunks) / normal_duration_s, 3)
        if normal_duration_s > 0.0
        else 0.0
    )
    normal_chunk_fpr = (
        round(float(false_alarm_chunks) / float(normal_chunks_total), 4)
        if normal_chunks_total > 0
        else 0.0
    )
    return {
        "streaming_window_s": float(window_s),
        "streaming_hop_s": float(hop_s),
        "calibration_mode": str(cal_mode),
        "calibration_quantile": float(quantile),
        "target_chunk_fpr": round(1.0 - float(quantile), 6),
        "normal_chunk_fpr": normal_chunk_fpr,
        "normal_chunks_total": int(normal_chunks_total),
        "false_alarm_chunks": int(false_alarm_chunks),
        "streaming_threshold": round(float(thr), 6),
        "chunk_latency_ms_median": round(float(np.median(chunk_lats)), 2),
        "chunk_latency_ms_p95": round(float(np.percentile(chunk_lats, 95)), 2),
        "time_to_first_flag_s_median": round(float(np.median(first_flags_s)), 3) if first_flags_s else None,
        "false_alarms_per_hour": fa_per_hour,
        "streaming_auc_source": round(float(s_metrics["auc_source"]), 4),
        "streaming_auc_target": round(float(s_metrics["auc_target"]), 4),
        "streaming_pauc": round(float(s_metrics["pauc"]), 4),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data/dcase2023"))
    ap.add_argument("--machines", nargs="+", default=["fan", "valve", "bearing"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--speech-band", choices=["keep", "drop", "both"], default="both")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--pooling", choices=["mean", "p95", "max_window"], default="mean")
    ap.add_argument("--streaming-window-s", type=float, default=2.0)
    ap.add_argument("--streaming-hop-s", type=float, default=1.0)
    ap.add_argument("--quantile", type=float, default=0.99)
    ap.add_argument("--workers", type=int, default=8, help="Parallel CPU threads for WAV loading")
    ap.add_argument("--featurize-batch-size", type=int, default=128, help="Batch size for batched torch.stft")
    ap.add_argument("--cache-dir", type=Path, default=None, help="Optional disk cache dir for .npz features")
    ap.add_argument("--no-feature-cache", action="store_true", help="Disable .npz disk feature caching")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on ConvNeXt autoencoder")
    ap.add_argument("--device", default=None)
    ap.add_argument("--smoke", action="store_true", help="Fast end-to-end verification pass")
    ap.add_argument("--out", type=Path, default=Path("results/dcase2023_convnext_gpu.json"))
    args = ap.parse_args(argv)

    import torch

    omp_env = os.environ.get("OMP_NUM_THREADS")
    if omp_env and omp_env.isdigit():
        torch.set_num_threads(max(1, int(omp_env)))

    t_wall_start = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tmp_ctx: Optional[tempfile.TemporaryDirectory[str]] = None
    try:
        data_root = args.data
        if args.smoke and not data_root.is_dir():
            tmp_ctx = tempfile.TemporaryDirectory()
            data_root = _create_synthetic_dcase_fixture(Path(tmp_ctx.name), args.machines)

        eff_device = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        if args.no_feature_cache:
            eff_cache_dir: Optional[Path] = None
        elif args.cache_dir is not None:
            eff_cache_dir = args.cache_dir
        elif args.smoke:
            eff_cache_dir = data_root / ".multires_cache_smoke"
        else:
            eff_cache_dir = data_root / ".multires_cache_v1"

        modes = {"keep": [False], "drop": [True], "both": [False, True]}[args.speech_band]
        seeds = [args.seeds[0]] if args.smoke else list(args.seeds)
        epochs = min(args.epochs, 2) if args.smoke else int(args.epochs)
        batch_size = min(args.batch_size, 16) if args.smoke else int(args.batch_size)
        feat_bs = min(args.featurize_batch_size, 32) if args.smoke else int(args.featurize_batch_size)
        max_patches = 256 if args.smoke else 6000

        # Preload waveforms once per machine
        machine_wavs: Dict[str, Tuple[List[Path], List[np.ndarray], List[Path], List[np.ndarray]]] = {}
        with ThreadPoolExecutor(max_workers=max(1, int(args.workers))) as pool:
            for m in args.machines:
                tr_p, te_p = _validate_machine_dirs(data_root, m)
                if args.smoke:
                    tr_p, te_p = _select_balanced_smoke_subset(tr_p, te_p)
                tr_w = list(pool.map(load_wav, tr_p))
                te_w = list(pool.map(load_wav, te_p))
                machine_wavs[m] = (tr_p, tr_w, te_p, te_w)

        # Benchmark sequential single-clip STFT vs batched torch.stft + disk feature cache
        first_m = args.machines[0]
        bench_wavs = machine_wavs[first_m][3] if len(machine_wavs[first_m][3]) >= 8 else machine_wavs[first_m][1]
        bench_sub = bench_wavs[: min(128 if not args.smoke else 8, len(bench_wavs))]
        frontend_bench = benchmark_multires_featurize_throughput(
            bench_sub,
            drop_speech_band=True,
            batch_size=feat_bs,
            device=eff_device,
            cache_dir=eff_cache_dir,
        )

        all_seed_rows: List[Dict[str, Any]] = []
        used_device = eff_device

        for drop_speech in modes:
            # Extract or load privacy-safe multi-resolution features ONCE per (machine, drop_speech) across all 3 seeds
            precomp: Dict[str, Dict[str, Any]] = {}
            for m in args.machines:
                tr_p, tr_w, te_p, te_w = machine_wavs[m]
                t_f = time.perf_counter()
                tr_feats, tr_hit, _ = load_or_compute_multires_features(
                    tr_w,
                    drop_speech_band=drop_speech,
                    batch_size=feat_bs,
                    device=eff_device,
                    cache_dir=eff_cache_dir,
                    cache_tag=f"{m}_train",
                    paths=tr_p,
                )
                te_feats, te_hit, _ = load_or_compute_multires_features(
                    te_w,
                    drop_speech_band=drop_speech,
                    batch_size=feat_bs,
                    device=eff_device,
                    cache_dir=eff_cache_dir,
                    cache_tag=f"{m}_test",
                    paths=te_p,
                )
                feat_s = round(time.perf_counter() - t_f, 3)

                tr_chunks: Optional[List[List[np.ndarray]]] = None
                te_chunks: Optional[List[List[np.ndarray]]] = None
                if drop_speech and args.streaming_window_s is not None and args.streaming_window_s > 0:
                    win_s, hop_s = float(args.streaming_window_s), float(args.streaming_hop_s)
                    tr_raw_slices = [slice_wav_chunks(w, win_s, hop_s, sr=SR) for w in tr_w]
                    tr_flat_wavs = [ch for sl in tr_raw_slices for ch in sl]
                    tr_flat_feats, _, _ = load_or_compute_multires_features(
                        tr_flat_wavs,
                        drop_speech_band=drop_speech,
                        batch_size=max(feat_bs, 256),
                        device=eff_device,
                        cache_dir=eff_cache_dir,
                        cache_tag=f"{m}_tr_chunks_{win_s:.2f}_{hop_s:.2f}",
                    )
                    tr_chunks = []
                    cur = 0
                    for sl in tr_raw_slices:
                        tr_chunks.append(tr_flat_feats[cur : cur + len(sl)])
                        cur += len(sl)

                    te_raw_slices = [slice_wav_chunks(w, win_s, hop_s, sr=SR) for w in te_w]
                    te_flat_wavs = [ch for sl in te_raw_slices for ch in sl]
                    te_flat_feats, _, _ = load_or_compute_multires_features(
                        te_flat_wavs,
                        drop_speech_band=drop_speech,
                        batch_size=max(feat_bs, 256),
                        device=eff_device,
                        cache_dir=eff_cache_dir,
                        cache_tag=f"{m}_te_chunks_{win_s:.2f}_{hop_s:.2f}",
                    )
                    te_chunks = []
                    cur = 0
                    for sl in te_raw_slices:
                        te_chunks.append(te_flat_feats[cur : cur + len(sl)])
                        cur += len(sl)

                precomp[m] = {
                    "tr_paths": tr_p,
                    "tr_wavs": tr_w,
                    "te_paths": te_p,
                    "te_wavs": te_w,
                    "tr_feats": tr_feats,
                    "te_feats": te_feats,
                    "feat_s": feat_s,
                    "feature_cache_hit": bool(tr_hit and te_hit),
                    "tr_chunks": tr_chunks,
                    "te_chunks": te_chunks,
                }

            for sd in seeds:
                for m in args.machines:
                    pm = precomp[m]
                    det = MultiResSpectralConvNeXtDetector(
                        dims=(16, 32, 48) if args.smoke else (32, 64, 96),
                        epochs=epochs,
                        batch_size=batch_size,
                        pooling=args.pooling,
                        max_patches=max_patches,
                        seed=sd,
                        device=args.device,
                        compile_model=args.compile,
                    )
                    used_device = det.device
                    t0 = time.perf_counter()
                    det.fit(pm["tr_feats"])
                    fit_s = round(time.perf_counter() - t0, 2)

                    scores = det.score_batch(pm["te_feats"])
                    m_res = dcase_metrics([p.name for p in pm["te_paths"]], scores)

                    lat_ms: List[float] = []
                    for w in pm["te_wavs"][: min(25, len(pm["te_wavs"]))]:
                        t_l = time.perf_counter()
                        det.score(batched_multi_res_featurize([w], drop_speech, device=used_device)[0])
                        lat_ms.append(1000.0 * (time.perf_counter() - t_l))

                    row: Dict[str, Any] = {
                        "machine": m,
                        "detector": det.name,
                        "seed": sd,
                        "pooling": args.pooling,
                        "drop_speech_band": bool(drop_speech),
                        "auc_source": round(float(m_res["auc_source"]), 4),
                        "auc_target": round(float(m_res["auc_target"]), 4),
                        "pauc": round(float(m_res["pauc"]), 4),
                        "n_train": len(pm["tr_paths"]),
                        "n_test": len(pm["te_paths"]),
                        "fit_s": fit_s,
                        "feature_s_all_clips": pm["feat_s"],
                        "feature_cache_hit": pm["feature_cache_hit"],
                        "latency_ms_median": round(float(np.median(lat_ms)), 2),
                        "latency_ms_p95": round(float(np.percentile(lat_ms, 95)), 2),
                    }

                    # Run window-matched 2.0s causal OOF conformal calibration on seed 0 (or smoke)
                    if (
                        drop_speech
                        and pm["tr_chunks"] is not None
                        and pm["te_chunks"] is not None
                        and sd == seeds[0]
                    ):
                        s_info = _evaluate_streaming_batched(
                            det,
                            pm["tr_feats"],
                            pm["tr_chunks"],
                            pm["te_paths"],
                            pm["te_wavs"],
                            pm["te_chunks"],
                            drop_speech_band=drop_speech,
                            window_s=float(args.streaming_window_s),
                            hop_s=float(args.streaming_hop_s),
                            quantile=float(args.quantile),
                        )
                        row.update(s_info)

                    all_seed_rows.append(row)
                    print(json.dumps(row), flush=True)

        # Aggregate per-(machine, drop_speech_band) and harmonic-mean summary across seeds
        aggregated_rows: List[Dict[str, Any]] = []
        for drop_speech in modes:
            for m in args.machines:
                sub = [
                    r
                    for r in all_seed_rows
                    if r["machine"] == m and r["drop_speech_band"] == bool(drop_speech)
                ]
                agg_r: Dict[str, Any] = {
                    "machine": m,
                    "detector": "spectral_convnext",
                    "drop_speech_band": bool(drop_speech),
                    "n_seeds": len(sub),
                    "auc_source": _mean_std([float(r["auc_source"]) for r in sub]),
                    "auc_target": _mean_std([float(r["auc_target"]) for r in sub]),
                    "pauc": _mean_std([float(r["pauc"]) for r in sub]),
                    "fit_s_mean": round(statistics.mean(float(r["fit_s"]) for r in sub), 2),
                    "latency_ms_median": round(
                        statistics.mean(float(r["latency_ms_median"]) for r in sub), 2
                    ),
                }
                stream_sub = [r for r in sub if "normal_chunk_fpr" in r]
                if stream_sub:
                    s0 = stream_sub[0]
                    for k in (
                        "streaming_window_s",
                        "streaming_hop_s",
                        "calibration_mode",
                        "calibration_quantile",
                        "target_chunk_fpr",
                        "normal_chunk_fpr",
                        "false_alarms_per_hour",
                        "time_to_first_flag_s_median",
                        "streaming_auc_source",
                        "streaming_auc_target",
                        "streaming_pauc",
                    ):
                        agg_r[k] = s0[k]
                aggregated_rows.append(agg_r)

        hmean_summary: List[Dict[str, Any]] = []
        for drop_speech in modes:
            seed_hmeans: List[float] = []
            for sd in seeds:
                sub_sd = [
                    r
                    for r in all_seed_rows
                    if r["seed"] == sd and r["drop_speech_band"] == bool(drop_speech)
                ]
                vals = [
                    max(float(v), 1e-6)
                    for r in sub_sd
                    for v in (r["auc_source"], r["auc_target"], r["pauc"])
                ]
                seed_hmeans.append(float(hmean(vals)))
            hmean_summary.append(
                {
                    "detector": "spectral_convnext",
                    "drop_speech_band": bool(drop_speech),
                    "hmean_all": _mean_std(seed_hmeans),
                    "seed_hmeans": [round(v, 4) for v in seed_hmeans],
                }
            )

        cpu_ref_path = REPO_ROOT / "results" / "dcase2023_cpu.json"
        cpu_ref_summary = (
            json.loads(cpu_ref_path.read_text(encoding="utf-8")).get("summary", [])
            if cpu_ref_path.is_file()
            else []
        )

        gpu_name = (
            torch.cuda.get_device_name(0)
            if used_device.startswith("cuda") and torch.cuda.is_available()
            else None
        )
        peak_vram_mb = (
            round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2)
            if used_device.startswith("cuda") and torch.cuda.is_available()
            else 0.0
        )

        report: Dict[str, Any] = {
            "schema": "lab-ears/dcase2023-convnext-gpu-benchmark/v1",
            "dataset": "DCASE 2023 Task 2 dev (Zenodo 7882613, CC BY 4.0)",
            "smoke": bool(args.smoke),
            "speech_band_filter_mode": (
                "multires_512_1024_2048_full_hann_skirt_plus_pre_stft_notch"
            ),
            "retained_bands_hz_when_dropped": [[0, 255], [3464, 8000]],
            "hardware": {
                "device": used_device,
                "gpu_name": gpu_name,
                "cpu": platform.processor() or platform.machine(),
                "omp_num_threads": torch.get_num_threads(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "wall_time_s": round(time.perf_counter() - t_wall_start, 2),
                "peak_vram_mb": peak_vram_mb,
            },
            "frontend_throughput_benchmark": frontend_bench,
            "hyperparameters": {
                "stft_windows": [512, 1024, 2048],
                "hop_samples": 512,
                "convnext_dims": [32, 64, 96],
                "mask_ratio": 0.35,
                "subspace_dim": 96,
                "knn_k": 3,
                "pooling": args.pooling,
                "seeds": seeds,
                "epochs": epochs,
                "batch_size": batch_size,
            },
            "aggregated_rows": aggregated_rows,
            "seed_rows": all_seed_rows,
            "summary": hmean_summary,
            "cpu_baseline_summary_reference": cpu_ref_summary,
        }

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({"hardware": report["hardware"], "summary": hmean_summary}, indent=2))
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
