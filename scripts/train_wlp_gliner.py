"""GLiNER-BioMed span baseline on WLP with dev-only selection (#45, week 2).

Steps (each seed):

1. convert ``WLP/train`` into GLiNER records with the four label prompts in
   ``protocol.span_baseline.LABEL_PROMPTS``;
2. fine-tune a GLiNER checkpoint (default ``Ihor/gliner-biomed-base-v1.0``),
   saving one checkpoint per epoch;
3. pick the (checkpoint, threshold) pair with the best ``WLP/dev`` micro exact
   F1, using the same bipartite scorer as ``results/wlp_learned_vs_rules.json``;
4. only with ``--score-test``: score ``WLP/test`` once with the selected pair,
   including the protocols whose text does not duplicate a train protocol.

``--zero-shot`` skips fine-tuning and writes a single dev-only reference row.
``--export DIR`` only writes the GLiNER JSON files (no ``gliner`` needed).
``--external-jsonl`` adds agreement against ``LinearChainSpanTagger`` (e.g.
BioProBench PQA). Fine-tuning needs ``pip install gliner`` and a GPU node.

Usage::

    python scripts/train_wlp_gliner.py --export data/gliner_wlp
    python scripts/train_wlp_gliner.py --zero-shot --out results/wlp_gliner_biomed_zeroshot_dev.json
    python scripts/train_wlp_gliner.py --seeds 0 1 2 --epochs 6 --device cuda --score-test \\
        --external-jsonl data/bioprobench/protocols.jsonl --out results/wlp_gliner_biomed.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from protocol.learned_tagger import CORE_LABELS, LinearChainSpanTagger, _round_eval_block  # noqa: E402
from protocol.span_baseline import (  # noqa: E402
    LABEL_PROMPTS,
    GlinerSpanExtractor,
    cross_extractor_agreement,
    evaluate_extractor_folder,
    seed_summary,
    select_threshold_on_dev,
    train_text_hashes,
    wlp_to_gliner_records,
)

DEFAULT_MODEL = "Ihor/gliner-biomed-base-v1.0"
DEFAULT_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7)


def export_records(train: Path, dev: Path, out_dir: Path) -> Dict[str, Dict[str, int]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for name, folder in (("train", train), ("dev", dev)):
        recs, st = wlp_to_gliner_records(folder)
        (out_dir / f"{name}.json").write_text(json.dumps(recs, ensure_ascii=False) + "\n", encoding="utf-8")
        stats[name] = st
    (out_dir / "label_prompts.json").write_text(json.dumps(LABEL_PROMPTS, indent=2) + "\n", encoding="utf-8")
    return stats


def finetune_gliner(model_name: str, train_records: List[Dict], out_dir: Path, *, seed: int, epochs: int,
                    lr: float, batch_size: int, device: str) -> List[Path]:  # pragma: no cover - GPU path
    """Fine-tune with the ``gliner`` trainer, one checkpoint per epoch; returns checkpoint dirs."""
    from gliner import GLiNER  # type: ignore[import-not-found]
    from gliner.data_processing.collator import DataCollator  # type: ignore[import-not-found]
    from gliner.training import Trainer, TrainingArguments  # type: ignore[import-not-found]

    model = GLiNER.from_pretrained(model_name)
    collator = DataCollator(model.config, data_processor=model.data_processor, prepare_labels=True)
    args = TrainingArguments(
        output_dir=str(out_dir),
        learning_rate=lr,
        weight_decay=0.01,
        others_lr=1e-5,
        others_weight_decay=0.01,
        lr_scheduler_type="linear",
        warmup_ratio=0.1,
        per_device_train_batch_size=batch_size,
        num_train_epochs=epochs,
        save_strategy="epoch",
        dataloader_num_workers=0,
        use_cpu=(device == "cpu"),
        report_to="none",
        seed=seed,
    )
    Trainer(model=model, args=args, train_dataset=train_records,
            tokenizer=model.data_processor.transformer_tokenizer, data_collator=collator).train()
    return sorted(out_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))


def select_on_dev(candidates: Dict[str, Callable[[], GlinerSpanExtractor]], dev: Path,
                  thresholds: Sequence[float]):
    """Return ``(name, extractor, history)`` with the best dev micro exact F1 over candidates x thresholds."""
    best = None
    history = []
    for name, make in candidates.items():
        ext = make()
        t, hist = select_threshold_on_dev(ext, dev, thresholds)
        history.append({"candidate": name, "selected_threshold": t, "sweep": hist})
        top = max(hist, key=lambda r: (r["dev_micro_f1_exact"], r["dev_micro_f1_overlap"], r["threshold"]))
        key = (top["dev_micro_f1_exact"], top["dev_micro_f1_overlap"])
        if best is None or key > best[0]:
            best = (key, name, ext)
    assert best is not None
    return best[1], best[2], history


def evaluate_selected(ext: GlinerSpanExtractor, train: Path, dev: Path, test: Optional[Path]) -> Dict[str, object]:
    hashes = train_text_hashes(train)
    out = {"dev": _round_eval_block(evaluate_extractor_folder(ext, dev, train_hashes=hashes))}
    if test is not None:
        out["test"] = _round_eval_block(evaluate_extractor_folder(ext, test, train_hashes=hashes))
    return out


def external_agreement(ext, tagger, paths: Sequence[Path]) -> List[Dict[str, object]]:
    reports = []
    for p in paths:
        if not p.is_file():
            continue
        texts = [str(json.loads(line).get("text", "") or "") for line in p.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        texts = [t for t in texts if t.strip()]
        reports.append({"jsonl": str(p), "versus": "LinearChainSpanTagger",
                        **cross_extractor_agreement(texts, ext, tagger)})
    return reports


def main(argv=None, *, model_loader: Callable[[str], object] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", type=Path, default=Path("data/WLP-Dataset/train"))
    ap.add_argument("--dev", type=Path, default=Path("data/WLP-Dataset/dev"))
    ap.add_argument("--test", type=Path, default=Path("data/WLP-Dataset/test"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--export", type=Path, default=None, help="only write GLiNER train/dev JSON to this folder")
    ap.add_argument("--zero-shot", action="store_true", help="no fine-tuning; dev-only reference row")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--thresholds", nargs="+", type=float, default=list(DEFAULT_THRESHOLDS))
    ap.add_argument("--work-dir", type=Path, default=Path("data/gliner_runs"))
    ap.add_argument("--score-test", action="store_true", help="score WLP/test once with the dev-selected model")
    ap.add_argument("--external-jsonl", nargs="*", type=Path, default=[])
    ap.add_argument("--out", type=Path, default=Path("results/wlp_gliner_biomed.json"))
    args = ap.parse_args(argv)

    if args.export is not None:
        print(json.dumps(export_records(args.train, args.dev, args.export), indent=2))
        return 0

    def load(path: str) -> GlinerSpanExtractor:
        if model_loader is not None:
            return GlinerSpanExtractor(model_loader(path))
        return GlinerSpanExtractor.from_pretrained(path)

    t0 = time.perf_counter()
    report: Dict[str, object] = {
        "issue": 45,
        "dataset": "WLP commit 1f51ae6e620a5aa3590acf725713f430783f56d7",
        "model": args.model,
        "label_prompts": LABEL_PROMPTS,
        "selection": "checkpoint and threshold selected on WLP/dev micro exact F1 only",
        "baselines_from_results_wlp_learned_vs_rules": {
            "linear_test_micro_f1_exact": 0.8761, "linear_unseen_test_micro_f1_exact": 0.8751,
            "linear_test_amount_f1_exact": 0.8199},
        "host": platform.platform(),
    }
    if args.zero_shot:
        name, ext, hist = select_on_dev({args.model: lambda: load(args.model)}, args.dev, args.thresholds)
        report["setting"] = "zero_shot_dev_only"
        report["dev_sweep"] = hist
        report["dev"] = evaluate_selected(ext, args.train, args.dev, None)["dev"]
    else:
        recs, stats = wlp_to_gliner_records(args.train)
        report["setting"] = "fine_tuned"
        report["train_records"] = stats
        runs = []
        tagger = None
        for seed in args.seeds:
            if model_loader is not None:
                ckpts = [args.model]  # test hook: no training
            else:  # pragma: no cover - GPU path
                ckpts = [str(p) for p in finetune_gliner(args.model, recs, args.work_dir / f"seed{seed}", seed=seed,
                                                         epochs=args.epochs, lr=args.lr,
                                                         batch_size=args.batch_size, device=args.device)]
            name, ext, hist = select_on_dev({c: (lambda c=c: load(c)) for c in ckpts}, args.dev, args.thresholds)
            run = {"seed": seed, "selected_checkpoint": name, "selected_threshold": ext.threshold, "dev_sweep": hist,
                   **evaluate_selected(ext, args.train, args.dev, args.test if args.score_test else None)}
            if args.external_jsonl:
                if tagger is None:
                    tagger = LinearChainSpanTagger(c_pa=0.25, fn_cost=1.30, epochs=14).fit(args.train)
                run["external_agreement"] = external_agreement(ext, tagger, args.external_jsonl)
            runs.append(run)
        report["runs"] = runs
        splits = ["dev"] + (["test"] if args.score_test else [])
        report["seed_summary"] = {
            sp: {
                "micro_f1_exact": seed_summary([r[sp]["micro"]["F1_exact"] for r in runs]),
                "micro_f1_overlap": seed_summary([r[sp]["micro"]["F1_overlap"] for r in runs]),
                "unseen_text_micro_f1_exact": seed_summary([r[sp]["unseen_text_micro_f1_exact"] for r in runs]),
                **{f"{lbl}_f1_exact": seed_summary([r[sp]["metrics"][lbl]["F1_exact"] for r in runs])
                   for lbl in CORE_LABELS},
            }
            for sp in splits
        }
    report["elapsed_s"] = round(time.perf_counter() - t0, 1)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report.get("seed_summary", report.get("dev")), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
