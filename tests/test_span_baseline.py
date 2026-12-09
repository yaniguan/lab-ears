"""Offline tests for the #45 span-baseline harness (no gliner, no network)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from demo.parse_protocol import find_spans as rule_spans
from protocol import LinearChainSpanTagger
from protocol.span_baseline import (
    LABEL_PROMPTS,
    GlinerSpanExtractor,
    classify_span_errors,
    cross_extractor_agreement,
    error_breakdown,
    evaluate_extractor_folder,
    predict_folder,
    seed_summary,
    select_threshold_on_dev,
    train_text_hashes,
    wlp_to_gliner_records,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_brat_doc(folder: Path, stem: str, text: str, spans: list[tuple[str, str]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.txt").write_text(text, encoding="utf-8")
    lines, pos = [], 0
    for idx, (lbl, sub) in enumerate(spans, start=1):
        s = text.index(sub, pos)
        pos = s + len(sub)
        lines.append(f"T{idx}\t{lbl} {s} {pos}\t{sub}")
    (folder / f"{stem}.ann").write_text("\n".join(lines) + "\n", encoding="utf-8")


DOCS = [
    ("Add 200 uL lysis buffer.\nIncubate at 37 °C for 15 min.\n",
     [("Amount", "200 uL"), ("Temperature", "37 °C"), ("Time", "15 min")]),
    ("Spin at 12,000 x g for 2 min.\nAdd 50 mL of water.\n",
     [("Speed", "12,000 x g"), ("Time", "2 min"), ("Amount", "50 mL")]),
    ("Transfer 1 mL to a new tube and heat to 95 °C for 5 min.\n",
     [("Amount", "1 mL"), ("Temperature", "95 °C"), ("Time", "5 min")]),
]


@pytest.fixture()
def wlp(tmp_path: Path):
    for split, docs in (("train", DOCS[:2]), ("dev", DOCS[1:]), ("test", DOCS[2:])):
        for i, (text, spans) in enumerate(docs):
            _write_brat_doc(tmp_path / split, f"protocol_{split}_{i}", text, spans)
    return tmp_path


class RuleGliner:
    """Stand-in for a GLiNER model: rule spans at score 0.9, one extra noisy 'Amount' at 0.35."""

    def __init__(self, *_):
        self.calls = 0

    def predict_entities(self, text, labels, threshold=0.5, flat_ner=True):
        self.calls += 1
        by_label = {LABEL_PROMPTS[k]: k for k in LABEL_PROMPTS}
        assert set(labels) == set(by_label)
        ents = [{"start": s, "end": e, "label": LABEL_PROMPTS[lbl], "score": 0.9, "text": text[s:e]}
                for lbl, s, e in rule_spans(text) if lbl in LABEL_PROMPTS]
        if "tube" in text:
            i = text.index("tube")
            ents.append({"start": i - 1, "end": i + 4, "label": LABEL_PROMPTS["Amount"], "score": 0.35})
        ents.append({"start": 0, "end": 3, "label": "not a wlp label", "score": 0.99})
        return [e for e in ents if e["score"] >= threshold]


def test_gliner_records_use_inclusive_token_indices(wlp: Path):
    recs, stats = wlp_to_gliner_records(wlp / "train")
    assert stats == {"documents": 2, "records": 4, "spans": 6, "unaligned": 0}
    first = recs[0]
    assert first["tokenized_text"][:3] == ["Add", "200", "uL"]
    assert first["ner"] == [[1, 2, LABEL_PROMPTS["Amount"]]]
    temp = recs[1]
    s, e, lbl = temp["ner"][0]
    assert temp["tokenized_text"][s : e + 1] == ["37", "°", "C"] and lbl == LABEL_PROMPTS["Temperature"]


def test_gliner_extractor_maps_prompts_and_line_offsets(wlp: Path):
    ext = GlinerSpanExtractor(RuleGliner(), threshold=0.5)
    text = DOCS[0][0]
    spans = ext.find_spans(text)
    assert ext.model.calls == 2  # one call per non-empty line
    assert ("Temperature", text.index("37 °C"), text.index("37 °C") + 5) in spans
    assert all(lbl in LABEL_PROMPTS for lbl, _, _ in spans)
    qs = ext.parse_quantities(text)
    assert [q.label for q in qs] == ["Amount", "Temperature", "Time"]

    ext.threshold = 0.3
    noisy = ext.find_spans(DOCS[2][0])
    i = DOCS[2][0].index("tube")
    assert ("Amount", i, i + 4) in noisy  # leading space trimmed


def test_shared_scorer_matches_linear_tagger_evaluate_folder(wlp: Path):
    tagger = LinearChainSpanTagger(epochs=4).fit(wlp / "train")
    ref = tagger.evaluate_folder(wlp / "dev")
    ours = evaluate_extractor_folder(tagger, wlp / "dev", train_hashes=train_text_hashes(wlp / "train"))
    assert ours["micro"] == ref["micro"] and ours["metrics"] == ref["metrics"]
    assert ours["upstream_text_sha256_duplicates"] == ref["upstream_text_sha256_duplicates"] == 1
    assert ours["unseen_text_micro_f1_exact"] == ref["unseen_text_micro_f1_exact"]


def test_threshold_selected_on_dev_and_agreement(wlp: Path):
    ext = GlinerSpanExtractor(RuleGliner())
    best, hist = select_threshold_on_dev(ext, wlp / "dev", thresholds=(0.3, 0.5))
    assert best == 0.5 and ext.threshold == 0.5
    assert hist[1]["dev_micro_f1_exact"] > hist[0]["dev_micro_f1_exact"]
    texts = [d[0] for d in DOCS]
    agree = cross_extractor_agreement(texts, ext, ext)
    assert agree["agreement_f1_exact"] == 1.0 and agree["spans_a"] == agree["spans_b"] > 0


def test_classify_span_errors_categories():
    gold = {("Amount", 10, 16), ("Amount", 30, 34), ("Time", 50, 56), ("Amount", 70, 75), ("Amount", 90, 95)}
    pred = {
        ("Amount", 10, 16),  # exact
        ("Amount", 28, 34),  # boundary, too wide
        ("Amount", 50, 56),  # type confusion (gold says Time)
        ("Speed", 70, 75),  # gold Amount covered by Speed
        ("Amount", 120, 125),  # spurious
    }
    errs = classify_span_errors(pred, gold, "Amount")
    cats = sorted(e["category"] for e in errs)
    assert cats == ["boundary", "missed", "spurious", "type_confusion_gold", "type_confusion_pred"]
    assert next(e for e in errs if e["category"] == "boundary")["kind"] == "too_wide"
    rows = [("d", "x" * 130, pred, gold)]
    bd = error_breakdown(rows, "Amount")
    assert bd["tp_exact"] == 1 and bd["fp_exact"] == 3 and bd["fn_exact"] == 3
    assert bd["type_confusion_other_label"] == {"Speed": 1, "Time": 1}
    assert sum(bd["share_of_exact_errors"].values()) == pytest.approx(1.0)


def test_error_breakdown_on_tagger_predictions(wlp: Path):
    tagger = LinearChainSpanTagger(epochs=4).fit(wlp / "train")
    rows, _ = predict_folder(tagger, wlp / "dev")
    bd = error_breakdown(rows, "Amount")
    c = bd["error_counts"]
    assert bd["fp_exact"] == c["boundary"] + c["type_confusion_pred"] + c["spurious"]
    assert bd["fn_exact"] == c["boundary"] + c["type_confusion_gold"] + c["missed"]


def test_seed_summary():
    s = seed_summary([0.8, 0.9, 1.0])
    assert s["mean"] == pytest.approx(0.9) and s["std"] == pytest.approx(0.1) and s["n_seeds"] == 3
    assert seed_summary([0.5])["std"] == 0.0


def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def test_scripts_end_to_end_with_stub_model(wlp: Path, tmp_path: Path):
    gl = _load_script("train_wlp_gliner")
    common = ["--train", str(wlp / "train"), "--dev", str(wlp / "dev"), "--test", str(wlp / "test"),
              "--thresholds", "0.3", "0.5"]
    assert gl.main(common + ["--export", str(tmp_path / "exp")]) == 0
    assert len(json.loads((tmp_path / "exp" / "train.json").read_text())) == 4

    out = tmp_path / "zs.json"
    assert gl.main(common + ["--zero-shot", "--out", str(out)], model_loader=RuleGliner) == 0
    zs = json.loads(out.read_text())
    assert zs["setting"] == "zero_shot_dev_only" and "test" not in json.dumps(zs["dev"])

    jsonl = tmp_path / "ext.jsonl"
    jsonl.write_text("\n".join(json.dumps({"text": d[0]}) for d in DOCS) + "\n", encoding="utf-8")
    out = tmp_path / "ft.json"
    assert gl.main(common + ["--seeds", "0", "1", "--score-test", "--external-jsonl", str(jsonl),
                             "--out", str(out)], model_loader=RuleGliner) == 0
    ft = json.loads(out.read_text())
    assert [r["seed"] for r in ft["runs"]] == [0, 1]
    assert ft["runs"][0]["test"]["protocols"] == 1
    assert ft["runs"][0]["external_agreement"][0]["n_texts"] == 3
    assert ft["seed_summary"]["test"]["micro_f1_exact"]["n_seeds"] == 2

    am = _load_script("wlp_amount_errors")
    out = tmp_path / "amount.json"
    assert am.main(["--train", str(wlp / "train"), "--dev", str(wlp / "dev"), "--epochs", "3",
                    "--out", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert set(rep["breakdown"]) == {"Amount", "Temperature", "Time", "Speed"}
    assert am.main(["--train", str(tmp_path / "missing"), "--out", str(out)]) == 1
