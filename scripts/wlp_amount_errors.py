"""Dev-only error breakdown of the LinearChainSpanTagger (#45, week 1, CPU).

Fits ``LinearChainSpanTagger`` on ``WLP/train`` with the committed dev-selected
hyperparameters (``c_pa=0.25, fn_cost=1.30, epochs=14``), predicts ``WLP/dev``
and splits every exact-match error of each label into boundary, type
confusion, missed and spurious (``protocol.span_baseline.error_breakdown``).
``WLP/test`` is never read.

Usage::

    python scripts/wlp_amount_errors.py \\
        --train data/WLP-Dataset/train --dev data/WLP-Dataset/dev \\
        --out results/wlp_amount_error_breakdown_dev.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from protocol.learned_tagger import CORE_LABELS, LinearChainSpanTagger, _round_eval_block  # noqa: E402
from protocol.span_baseline import (  # noqa: E402
    error_breakdown,
    evaluate_extractor_folder,
    predict_folder,
    train_text_hashes,
)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", type=Path, default=Path("data/WLP-Dataset/train"))
    ap.add_argument("--dev", type=Path, default=Path("data/WLP-Dataset/dev"))
    ap.add_argument("--c-pa", type=float, default=0.25)
    ap.add_argument("--fn-cost", type=float, default=1.30)
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--max-examples", type=int, default=8)
    ap.add_argument("--out", type=Path, default=Path("results/wlp_amount_error_breakdown_dev.json"))
    args = ap.parse_args(argv)
    try:
        t0 = time.perf_counter()
        tagger = LinearChainSpanTagger(c_pa=args.c_pa, fn_cost=args.fn_cost, epochs=args.epochs).fit(args.train)
        fit_s = round(time.perf_counter() - t0, 1)
        dev_block = _round_eval_block(
            evaluate_extractor_folder(tagger, args.dev, train_hashes=train_text_hashes(args.train))
        )
        rows, _ = predict_folder(tagger, args.dev)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    report = {
        "issue": 45,
        "split": "WLP/dev (selection split; WLP/test not read)",
        "extractor": "LinearChainSpanTagger",
        "hyperparameters": {"c_pa": args.c_pa, "fn_cost": args.fn_cost, "epochs": args.epochs, "fit_s": fit_s},
        "dev_scores_shared_scorer": dev_block,
        "error_categories": {
            "boundary": "prediction overlaps a same-label gold span with different offsets (1 FP + 1 FN)",
            "type_confusion_pred": "prediction of this label overlaps only a gold span of another label",
            "type_confusion_gold": "gold span of this label covered only by a prediction of another label",
            "missed": "remaining gold span of this label",
            "spurious": "remaining prediction of this label",
        },
        "breakdown": {lbl: error_breakdown(rows, lbl, max_examples=args.max_examples) for lbl in CORE_LABELS},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    amt = report["breakdown"]["Amount"]
    print(json.dumps({"dev_micro": dev_block["micro"], "amount_errors": amt["error_counts"],  # type: ignore[index]
                      "amount_boundary_kinds": amt["boundary_kinds"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
