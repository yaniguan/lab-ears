"""Zero-leakage GPU training & 3-seed evaluation for `TransformerBioesCrfTagger` on WLP.

Fits `TransformerBioesCrfTagger` (`allenai/scibert_scivocab_uncased` + first-piece subword
pooling + constrained 17-state BIOES Linear-Chain CRF) strictly on `WLP/train` (374 protocols),
selects hyperparameters and checkpoints strictly on `WLP/dev` (123 protocols), and evaluates
once across 3 seeds (`0, 1, 2`) on held-out `WLP/test` (125 total + 121 unseen-SHA256 protocols)
plus zero-shot external transfer on `BioProBench` and `BioPlanner`.

Usage:
    python scripts/train_wlp_gpu.py \\
        --train data/WLP-Dataset/train \\
        --dev data/WLP-Dataset/dev \\
        --test data/WLP-Dataset/test \\
        --external-jsonl data/bioprobench/protocols.jsonl data/bioplanner_bioprot/protocols.jsonl \\
        --out results/wlp_neural_gpu.json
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
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.parse_protocol import evaluate_folder as evaluate_rule_folder  # noqa: E402
from protocol.learned_tagger import (  # noqa: E402
    CORE_LABELS,
    LinearChainSpanTagger,
    _compute_corpus_metrics,
    _doc_sha256,
    _load_brat_documents,
    _pool_split_blocks,
    _round_eval_block,
    evaluate_external_jsonl,
)
from protocol.neural_tagger import (  # noqa: E402
    DEFAULT_SCIBERT_ENCODER,
    TINY_OFFLINE_ENCODER,
    TransformerBioesCrfTagger,
)


def _write_synthetic_smoke_wlp(root: Path) -> Tuple[Path, Path, Path, Path]:
    """Create a tiny self-contained BRAT fixture when WLP-Dataset is absent in local --smoke."""
    samples = {
        "train": [
            (
                "Add 200 uL lysis buffer, incubate at 37 °C for 15 min, and spin at 12,000 x g.",
                [("Amount", "200 uL"), ("Temperature", "37 °C"), ("Time", "15 min"), ("Speed", "12,000 x g")],
            ),
            (
                "Transfer 50 uL sample, heat at 95 °C for 5 min, then centrifuge at 3000 rpm.",
                [("Amount", "50 uL"), ("Temperature", "95 °C"), ("Time", "5 min"), ("Speed", "3000 rpm")],
            ),
            (
                "Mix 10 mL ethanol, chill at -20 °C overnight, and spin at 4000 rpm.",
                [("Amount", "10 mL"), ("Temperature", "-20 °C"), ("Time", "overnight"), ("Speed", "4000 rpm")],
            ),
            (
                "Dispense 15 uL master mix at room temperature for 10 min.",
                [("Amount", "15 uL"), ("Temperature", "room temperature"), ("Time", "10 min")],
            ),
        ],
        "dev": [
            (
                "Add 100 uL elution buffer, incubate at 65 °C for 10 min, and spin at 14,000 x g.",
                [("Amount", "100 uL"), ("Temperature", "65 °C"), ("Time", "10 min"), ("Speed", "14,000 x g")],
            ),
            (
                "Transfer 25 uL supernatant at 4 °C for 30 min.",
                [("Amount", "25 uL"), ("Temperature", "4 °C"), ("Time", "30 min")],
            ),
        ],
        "test": [
            (
                "Dispense 25 uL enzyme, incubate at 37 °C for 20 min, and centrifuge at 5000 rpm.",
                [("Amount", "25 uL"), ("Temperature", "37 °C"), ("Time", "20 min"), ("Speed", "5000 rpm")],
            ),
            (
                "Add 500 uL wash buffer at 25 °C for 2 min and spin at 10,000 x g.",
                [("Amount", "500 uL"), ("Temperature", "25 °C"), ("Time", "2 min"), ("Speed", "10,000 x g")],
            ),
        ],
    }
    for split, items in samples.items():
        sp_dir = root / split
        sp_dir.mkdir(parents=True, exist_ok=True)
        for idx, (txt, spans) in enumerate(items):
            (sp_dir / f"{split}_{idx}.txt").write_text(txt, encoding="utf-8")
            ann_lines = []
            cursor = 0
            for t_i, (lbl, surface) in enumerate(spans, start=1):
                s = txt.index(surface, cursor)
                e = s + len(surface)
                cursor = e
                ann_lines.append(f"T{t_i}\t{lbl} {s} {e}\t{surface}")
            (sp_dir / f"{split}_{idx}.ann").write_text("\n".join(ann_lines) + "\n", encoding="utf-8")

    ext_path = root / "bioprobench_smoke.jsonl"
    ext_path.write_text(
        json.dumps(
            {
                "dataset_id": "bioprobench",
                "record_id": "smoke_0",
                "text": "Add 50 uL buffer, incubate at 37 °C for 15 min, and spin at 3000 rpm.",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    return root / "train", root / "dev", root / "test", ext_path


def _evaluate_docs_with_tagger(
    tagger: TransformerBioesCrfTagger,
    docs: Sequence[Tuple[str, str, Any]],
    ann_totals: Dict[str, int],
    *,
    folder_resolved: str,
    forbid_train_overlap: bool,
) -> Dict[str, Any]:
    id_overlap = sum(1 for doc_id, _, _ in docs if f"{folder_resolved}:{doc_id}" in tagger.train_doc_ids_)
    if forbid_train_overlap and id_overlap > 0:
        raise ValueError(f"Data leakage detected: {id_overlap} overlapping document(s)")

    sha_overlap = sum(1 for _, txt, _ in docs if _doc_sha256(txt) in tagger.train_doc_sha256s_)
    preds = tagger.find_spans_batch([txt for _, txt, _ in docs])
    all_pairs = []
    unseen_pairs = []
    for pred, (_, txt, gold) in zip(preds, docs):
        all_pairs.append((pred, gold))
        if _doc_sha256(txt) not in tagger.train_doc_sha256s_:
            unseen_pairs.append((pred, gold))

    metrics, micro = _compute_corpus_metrics(tagger.labels, all_pairs)
    _, unseen_micro = _compute_corpus_metrics(tagger.labels, unseen_pairs)
    raw = {
        "protocols": len(docs),
        "train_overlap_documents": id_overlap,
        "upstream_text_sha256_duplicates": sha_overlap,
        "unseen_text_protocols": len(unseen_pairs),
        "unseen_text_micro_f1_exact": round(float(unseen_micro["F1_exact"]), 4),
        "unseen_text_micro_f1_overlap": round(float(unseen_micro["F1_overlap"]), 4),
        "metrics": metrics,
        "micro": micro,
        **ann_totals,
    }
    return _round_eval_block(raw)


def _mean_std(vals: Sequence[float]) -> Dict[str, float]:
    m = statistics.mean(vals) if vals else 0.0
    sd = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": round(float(m), 4), "std": round(float(sd), 4)}


def _aggregate_seed_splits(seed_runs: Sequence[Dict[str, Any]], split_name: str) -> Dict[str, Any]:
    by_label: Dict[str, Any] = {}
    for lbl in CORE_LABELS:
        by_label[lbl] = {
            metric_k: _mean_std([float(r["splits"][split_name]["metrics"][lbl][metric_k]) for r in seed_runs])
            for metric_k in ("P_exact", "R_exact", "F1_exact", "P_overlap", "R_overlap", "F1_overlap")
        }
        by_label[lbl]["gold"] = int(seed_runs[0]["splits"][split_name]["metrics"][lbl]["gold"])

    micro_agg: Dict[str, Any] = {
        metric_k: _mean_std([float(r["splits"][split_name]["micro"][metric_k]) for r in seed_runs])
        for metric_k in ("P_exact", "R_exact", "F1_exact", "P_overlap", "R_overlap", "F1_overlap")
    }
    micro_agg["gold"] = int(seed_runs[0]["splits"][split_name]["micro"]["gold"])

    out: Dict[str, Any] = {
        "protocols": int(seed_runs[0]["splits"][split_name]["protocols"]),
        "metrics": by_label,
        "micro": micro_agg,
    }
    if "unseen_text_micro_f1_exact" in seed_runs[0]["splits"][split_name]:
        out["upstream_text_sha256_duplicates"] = int(
            seed_runs[0]["splits"][split_name]["upstream_text_sha256_duplicates"]
        )
        out["unseen_text_protocols"] = int(seed_runs[0]["splits"][split_name]["unseen_text_protocols"])
        out["unseen_text_micro_f1_exact"] = _mean_std(
            [float(r["splits"][split_name]["unseen_text_micro_f1_exact"]) for r in seed_runs]
        )
        out["unseen_text_micro_f1_overlap"] = _mean_std(
            [float(r["splits"][split_name]["unseen_text_micro_f1_overlap"]) for r in seed_runs]
        )
    return out


def _evaluate_external_jsonl_truncated(
    jsonl_path: Path,
    tagger: Any,
    *,
    max_records: Optional[int] = None,
) -> Dict[str, Any]:
    if max_records is None:
        return evaluate_external_jsonl(jsonl_path, tagger)  # type: ignore[arg-type]
    lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()][:max_records]
    with tempfile.TemporaryDirectory() as td:
        sub_p = Path(td) / jsonl_path.name
        sub_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return evaluate_external_jsonl(sub_p, tagger)  # type: ignore[arg-type]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", type=Path, default=Path("data/WLP-Dataset/train"))
    ap.add_argument("--dev", type=Path, default=Path("data/WLP-Dataset/dev"))
    ap.add_argument("--test", type=Path, default=Path("data/WLP-Dataset/test"))
    ap.add_argument("--encoder", default=DEFAULT_SCIBERT_ENCODER, help="Pretrained HuggingFace encoder ID or path")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--encoder-lr", type=float, default=3.5e-5)
    ap.add_argument("--head-lr", type=float, default=1.0e-3)
    ap.add_argument("--fn-margin", type=float, default=0.20)
    ap.add_argument("--tune-on-dev", action="store_true", help="Select (encoder_lr, fn_margin) strictly on WLP/dev")
    ap.add_argument("--external-jsonl", nargs="*", type=Path, default=None)
    ap.add_argument("--device", default=None, help="Explicit device ('cuda' or 'cpu')")
    ap.add_argument("--local-files-only", action="store_true", help="Force offline HF cache loading")
    ap.add_argument("--compile", action="store_true", help="Enable torch.compile on Transformer encoder")
    ap.add_argument("--smoke", action="store_true", help="Fast end-to-end verification pass")
    ap.add_argument("--smoke-tiny-encoder", action="store_true", help="Use zero-network tiny BERT in --smoke")
    ap.add_argument("--out", type=Path, default=Path("results/wlp_neural_gpu.json"))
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
        train_p, dev_p, test_p = args.train, args.dev, args.test
        ext_paths: List[Path] = list(args.external_jsonl) if args.external_jsonl else []

        if args.smoke and not train_p.is_dir():
            tmp_ctx = tempfile.TemporaryDirectory()
            s_tr, s_dv, s_te, s_ext = _write_synthetic_smoke_wlp(Path(tmp_ctx.name))
            train_p, dev_p, test_p = s_tr, s_dv, s_te
            if not ext_paths:
                ext_paths = [s_ext]

        train_res = str(train_p.resolve())
        dev_res = str(dev_p.resolve())
        test_res = str(test_p.resolve())
        if len({train_res, dev_res, test_res}) != 3:
            raise ValueError("Zero-leakage violation: train, dev, and test directories must all be distinct")

        train_docs, train_ann_st = _load_brat_documents(train_p, labels=CORE_LABELS)
        dev_docs, dev_ann_st = _load_brat_documents(dev_p, labels=CORE_LABELS)
        test_docs, test_ann_st = _load_brat_documents(test_p, labels=CORE_LABELS)

        encoder_id = TINY_OFFLINE_ENCODER if (args.smoke and args.smoke_tiny_encoder) else args.encoder
        seeds = [args.seeds[0]] if args.smoke else list(args.seeds)
        epochs = min(args.epochs, 2) if args.smoke else int(args.epochs)
        batch_size = min(args.batch_size, 4) if args.smoke else int(args.batch_size)
        ext_cap: Optional[int] = 8 if args.smoke else None

        if args.smoke:
            train_docs = list(train_docs[:8])
            dev_docs = list(dev_docs[:4])
            test_docs = list(test_docs[:4])

        selected_lr = float(args.encoder_lr)
        selected_fn_margin = float(args.fn_margin)
        dev_search_log: List[Dict[str, Any]] = []
        cached_seed0_tagger: Optional[TransformerBioesCrfTagger] = None
        cached_seed0_fit_s: Optional[float] = None

        if args.tune_on_dev and not args.smoke:
            candidates = [
                (3.0e-5, 0.15),
                (4.0e-5, 0.25),
            ]
            best_dev_key = (-1.0, -1.0)
            for cand_lr, cand_margin in candidates:
                t_c = time.perf_counter()
                cand_model = TransformerBioesCrfTagger(
                    encoder_name_or_path=encoder_id,
                    labels=CORE_LABELS,
                    encoder_lr=cand_lr,
                    head_lr=args.head_lr,
                    epochs=epochs,
                    batch_size=batch_size,
                    fn_margin=cand_margin,
                    seed=seeds[0],
                    device=args.device,
                    local_files_only=args.local_files_only,
                    compile_model=args.compile,
                ).fit_documents(train_docs, dev_documents=dev_docs, source_tag=train_res)
                cand_fit_s = round(time.perf_counter() - t_c, 2)
                dev_eval = _evaluate_docs_with_tagger(
                    cand_model,
                    dev_docs,
                    dev_ann_st,
                    folder_resolved=dev_res,
                    forbid_train_overlap=True,
                )
                f1_ex = float(dev_eval["micro"]["F1_exact"])
                f1_ov = float(dev_eval["micro"]["F1_overlap"])
                dev_search_log.append(
                    {
                        "encoder_lr": cand_lr,
                        "fn_margin": cand_margin,
                        "best_dev_epoch": cand_model.best_dev_epoch_,
                        "dev_micro_f1_exact": f1_ex,
                        "dev_micro_f1_overlap": f1_ov,
                        "fit_s": cand_fit_s,
                    }
                )
                key = (f1_ex, f1_ov)
                if key > best_dev_key:
                    best_dev_key = key
                    selected_lr = cand_lr
                    selected_fn_margin = cand_margin
                    cached_seed0_tagger = cand_model
                    cached_seed0_fit_s = cand_fit_s

        seed_runs: List[Dict[str, Any]] = []
        used_device = "cpu"
        inference_bench: Optional[Dict[str, Any]] = None
        for sd in seeds:
            if sd == seeds[0] and cached_seed0_tagger is not None and cached_seed0_fit_s is not None:
                tagger = cached_seed0_tagger
                fit_s = cached_seed0_fit_s
            else:
                t_s = time.perf_counter()
                tagger = TransformerBioesCrfTagger(
                    encoder_name_or_path=encoder_id,
                    labels=CORE_LABELS,
                    encoder_lr=selected_lr,
                    head_lr=args.head_lr,
                    epochs=epochs,
                    batch_size=batch_size,
                    fn_margin=selected_fn_margin,
                    seed=sd,
                    device=args.device,
                    local_files_only=args.local_files_only,
                    compile_model=args.compile,
                ).fit_documents(train_docs, dev_documents=dev_docs, source_tag=train_res)
                fit_s = round(time.perf_counter() - t_s, 2)
            used_device = tagger.device
            if inference_bench is None:
                inference_bench = tagger.benchmark_inference_throughput([txt for _, txt, _ in dev_docs])

            tr_block = _evaluate_docs_with_tagger(
                tagger, train_docs, train_ann_st, folder_resolved=train_res, forbid_train_overlap=False
            )
            dv_block = _evaluate_docs_with_tagger(
                tagger, dev_docs, dev_ann_st, folder_resolved=dev_res, forbid_train_overlap=True
            )
            te_block = _evaluate_docs_with_tagger(
                tagger, test_docs, test_ann_st, folder_resolved=test_res, forbid_train_overlap=True
            )
            pooled_block = _pool_split_blocks([tr_block, dv_block, te_block], CORE_LABELS)

            ext_seed: List[Dict[str, Any]] = []
            for ext_p in ext_paths:
                if ext_p.is_file():
                    ext_seed.append(_evaluate_external_jsonl_truncated(ext_p, tagger, max_records=ext_cap))

            seed_runs.append(
                {
                    "seed": sd,
                    "fit_s": fit_s,
                    "best_dev_epoch": tagger.best_dev_epoch_,
                    "best_dev_micro_f1_exact": tagger.best_dev_micro_f1_exact_,
                    "splits": {
                        "train": tr_block,
                        "dev": dv_block,
                        "test": te_block,
                        "pooled_622": pooled_block,
                    },
                    "external_transfer": ext_seed,
                }
            )

        agg_splits = {
            sp: _aggregate_seed_splits(seed_runs, sp)
            for sp in ("train", "dev", "test", "pooled_622")
        }

        ext_agg: List[Dict[str, Any]] = []
        if seed_runs and seed_runs[0]["external_transfer"]:
            n_ext = len(seed_runs[0]["external_transfer"])
            for idx in range(n_ext):
                items = [r["external_transfer"][idx] for r in seed_runs]
                ext_agg.append(
                    {
                        "dataset_id": items[0]["dataset_id"],
                        "n_protocols": int(items[0]["n_protocols"]),
                        "protocols_with_learned_spans": _mean_std(
                            [float(it["protocols_with_learned_spans"]) for it in items]
                        ),
                        "learned_total_spans": _mean_std([float(it["learned_total_spans"]) for it in items]),
                        "rule_total_spans": int(items[0]["rule_total_spans"]),
                        "learned_spans_by_label": {
                            lbl: _mean_std([float(it["learned_spans_by_label"][lbl]) for it in items])
                            for lbl in CORE_LABELS
                        },
                        "cross_extractor_f1_exact": _mean_std(
                            [float(it["cross_extractor_f1_exact"]) for it in items]
                        ),
                        "cross_extractor_f1_overlap": _mean_std(
                            [float(it["cross_extractor_f1_overlap"]) for it in items]
                        ),
                    }
                )

        # Reference PA-II linear-chain baseline on the identical loaded documents
        pa_tagger = LinearChainSpanTagger(c_pa=0.25, fn_cost=1.30, epochs=2 if args.smoke else 14, seed=42)
        pa_tagger.fit_documents(train_docs, source_tag=train_res)
        pa_test_pairs = [(pa_tagger.find_spans(txt), gold) for _, txt, gold in test_docs]
        pa_metrics, pa_micro = _compute_corpus_metrics(CORE_LABELS, pa_test_pairs)
        pa_test_block = _round_eval_block(
            {"protocols": len(test_docs), "metrics": pa_metrics, "micro": pa_micro}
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
            "schema": "lab-ears/wlp-neural-gpu-benchmark/v1",
            "dataset": "Wet Lab Protocols (WLP, Kulkarni et al. NAACL 2018, commit 1f51ae6e620a5aa3590acf725713f430783f56d7)",
            "smoke": bool(args.smoke),
            "zero_leakage_protocol": (
                "TransformerBioesCrfTagger pretrained scientific encoder + subword first-piece pooling + "
                "constrained 17-state BIOES Linear-Chain CRF fit strictly on WLP/train; checkpoint and "
                "hyperparameters selected strictly on WLP/dev; WLP/test evaluated once per seed with "
                "SHA-256 duplicate auditing."
            ),
            "hardware": {
                "device": used_device,
                "gpu_name": gpu_name,
                "cpu": platform.processor() or platform.machine(),
                "omp_num_threads": torch.get_num_threads(),
                "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "wall_time_s": round(time.perf_counter() - t_wall_start, 2),
                "peak_vram_mb": peak_vram_mb,
            },
            "inference_throughput_benchmark": inference_bench,
            "hyperparameters": {
                "encoder": encoder_id,
                "subword_pooling": "first_piece_plus_orthographic",
                "crf_states": 17,
                "seeds": seeds,
                "epochs": epochs,
                "batch_size": batch_size,
                "encoder_lr": selected_lr,
                "head_lr": float(args.head_lr),
                "fn_margin": selected_fn_margin,
            },
            "dev_hyperparameter_search": dev_search_log,
            "scibert_bioes_crf_summary": agg_splits,
            "scibert_bioes_crf_seeds": seed_runs,
            "external_transfer_summary": ext_agg,
            "linear_pa2_test_reference": pa_test_block,
        }
        if not args.smoke and test_p.is_dir():
            report["rule_based_test_reference"] = _round_eval_block(evaluate_rule_folder(test_p))

        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "device": used_device,
                    "gpu_name": gpu_name,
                    "seeds": seeds,
                    "test_micro_f1_exact": agg_splits["test"]["micro"]["F1_exact"],
                    "test_amount_f1_exact": agg_splits["test"]["metrics"]["Amount"]["F1_exact"],
                    "pa2_test_micro_f1_exact": pa_test_block["micro"]["F1_exact"],
                    "wall_time_s": report["hardware"]["wall_time_s"],
                },
                indent=2,
            )
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
