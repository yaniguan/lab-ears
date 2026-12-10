"""Pretrained span-classifier baseline harness for WLP (#45).

Any object with ``labels`` and ``find_spans(text) -> {(label, start, end)}``
is a span extractor. This module scores extractors with exactly the same
BRAT loader, 1-to-1 bipartite overlap scorer, SHA-256 unseen-text subset
and ``parse_quantities()`` normalization as
:class:`protocol.learned_tagger.LinearChainSpanTagger`, so a GLiNER-BioMed
row is directly comparable with ``results/wlp_learned_vs_rules.json``.

Pieces:

* :func:`evaluate_extractor_folder`: per-label and micro exact/overlap
  P/R/F1, plus micro F1 on protocols whose text does not duplicate a train
  protocol (the 121 unseen test protocols);
* :func:`classify_span_errors` / :func:`error_breakdown`: split one label's
  exact-match errors into boundary, type confusion, missed and spurious;
* :func:`wlp_to_gliner_records`: WLP BRAT -> GLiNER training records
  (``tokenized_text`` + inclusive token-index ``ner`` triples, one record per line);
* :class:`GlinerSpanExtractor`: wraps a GLiNER model (anything with
  ``predict_entities(text, labels, threshold=..., flat_ner=...)``) and maps
  its natural-language prompts back to WLP labels;
* :func:`select_threshold_on_dev` and :func:`cross_extractor_agreement`.

``gliner`` itself is imported lazily and only by
:meth:`GlinerSpanExtractor.from_pretrained`.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from demo.parse_protocol import ParsedQuantity, _normalize_span, count_overlap_matches, overlaps
from protocol.learned_tagger import (
    CORE_LABELS,
    _compute_corpus_metrics,
    _doc_sha256,
    _load_brat_documents,
    tokenize_protocol_lines,
)

Span = Tuple[str, int, int]

# Plain-language entity-type prompts for the four WLP labels.
LABEL_PROMPTS: Dict[str, str] = {
    "Amount": "amount of reagent (volume, mass, moles or count)",
    "Temperature": "temperature",
    "Time": "time duration",
    "Speed": "centrifuge or shaker speed",
}


def _line_offsets(text: str) -> List[Tuple[int, str]]:
    out, pos = [], 0
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        if body.strip():
            out.append((pos, body))
        pos += len(line)
    return out


def train_text_hashes(train_folder: Path | str) -> Set[str]:
    docs, _ = _load_brat_documents(train_folder, labels=CORE_LABELS)
    return {_doc_sha256(txt) for _, txt, _ in docs}


def predict_folder(extractor, folder: Path | str, *, labels: Sequence[str] = CORE_LABELS):
    """Return ``[(doc_id, text, pred, gold)]`` for every BRAT document in ``folder``."""
    docs, totals = _load_brat_documents(folder, labels=labels)
    batch = getattr(extractor, "find_spans_batch", None)
    preds = batch([t for _, t, _ in docs]) if callable(batch) else [extractor.find_spans(t) for _, t, _ in docs]
    rows = [(d, t, {s for s in p if s[0] in labels}, g) for (d, t, g), p in zip(docs, preds)]
    return rows, totals


def evaluate_extractor_folder(
    extractor,
    folder: Path | str,
    *,
    train_hashes: Optional[Set[str]] = None,
    labels: Sequence[str] = CORE_LABELS,
) -> Dict[str, object]:
    """Score ``extractor`` on a BRAT folder with the shared bipartite scorer."""
    rows, totals = predict_folder(extractor, folder, labels=labels)
    seen = train_hashes or set()
    pairs = [(p, g) for _, _, p, g in rows]
    unseen = [(p, g) for _, t, p, g in rows if _doc_sha256(t) not in seen]
    metrics, micro = _compute_corpus_metrics(labels, pairs)
    _, unseen_micro = _compute_corpus_metrics(labels, unseen)
    return {
        "protocols": len(rows),
        "upstream_text_sha256_duplicates": len(rows) - len(unseen),
        "unseen_text_protocols": len(unseen),
        "unseen_text_micro_f1_exact": round(float(unseen_micro["F1_exact"]), 4),
        "unseen_text_micro_f1_overlap": round(float(unseen_micro["F1_overlap"]), 4),
        "metrics": metrics,
        "micro": micro,
        **totals,
    }


def _match_overlapping(preds: List[Span], golds: List[Span]) -> List[Tuple[Span, Span]]:
    """Maximum 1-to-1 overlap matching (same augmenting-path rule as ``count_overlap_matches``)."""
    adj = [sorted((j for j, g in enumerate(golds) if overlaps(p, g)),
                  key=lambda j: -(min(p[2], golds[j][2]) - max(p[1], golds[j][1]))) for p in preds]
    match_g = [-1] * len(golds)

    def dfs(u: int, seen: List[bool]) -> bool:
        for v in adj[u]:
            if not seen[v]:
                seen[v] = True
                if match_g[v] == -1 or dfs(match_g[v], seen):
                    match_g[v] = u
                    return True
        return False

    for u in range(len(preds)):
        dfs(u, [False] * len(golds))
    return [(preds[u], golds[v]) for v, u in enumerate(match_g) if u != -1]


def _any_overlap(span: Span, others: Iterable[Span]) -> Optional[Span]:
    for o in sorted(others, key=lambda x: (x[1], x[2], x[0])):
        if o[0] != span[0] and span[1] < o[2] and o[1] < span[2]:
            return o
    return None


def classify_span_errors(pred: Set[Span], gold: Set[Span], label: str) -> List[Dict[str, object]]:
    """List every exact-match error of ``label`` in one document.

    Categories (each exact false positive / false negative lands in one):

    * ``boundary``: a ``label`` prediction overlaps a ``label`` gold span but
      the offsets differ (sub-kinds ``too_wide``, ``too_narrow``, ``shifted``);
      one boundary error is one FP plus one FN;
    * ``type_confusion_pred``: a ``label`` prediction overlaps only gold spans
      of another label;
    * ``type_confusion_gold``: a ``label`` gold span is covered only by
      predictions of another label;
    * ``spurious``: any other ``label`` prediction (no gold overlap, or a
      second prediction on a gold span that is already matched);
    * ``missed``: any other ``label`` gold span.
    """
    p_l = sorted({s for s in pred if s[0] == label} - gold, key=lambda x: (x[1], x[2]))
    g_l = sorted({s for s in gold if s[0] == label} - pred, key=lambda x: (x[1], x[2]))
    errors: List[Dict[str, object]] = []
    pairs = _match_overlapping(p_l, g_l)
    used_p = {p for p, _ in pairs}
    used_g = {g for _, g in pairs}
    for p, g in pairs:
        if p[1] <= g[1] and p[2] >= g[2]:
            kind = "too_wide"
        elif p[1] >= g[1] and p[2] <= g[2]:
            kind = "too_narrow"
        else:
            kind = "shifted"
        errors.append({"category": "boundary", "kind": kind, "pred": p, "gold": g})
    for p in p_l:
        if p in used_p:
            continue
        other = _any_overlap(p, gold)
        if other is not None:
            errors.append({"category": "type_confusion_pred", "pred": p, "gold": other})
        else:
            errors.append({"category": "spurious", "pred": p, "gold": None})
    for g in g_l:
        if g in used_g:
            continue
        other = _any_overlap(g, pred)
        if other is not None:
            errors.append({"category": "type_confusion_gold", "pred": other, "gold": g})
        else:
            errors.append({"category": "missed", "pred": None, "gold": g})
    return errors


def _snippet(text: str, span: Optional[Span]) -> Optional[str]:
    if span is None:
        return None
    return text[span[1] : span[2]]


def error_breakdown(
    rows: Sequence[Tuple[str, str, Set[Span], Set[Span]]],
    label: str = "Amount",
    *,
    max_examples: int = 8,
) -> Dict[str, object]:
    """Aggregate :func:`classify_span_errors` over ``predict_folder`` rows."""
    cats = ("boundary", "type_confusion_pred", "type_confusion_gold", "missed", "spurious")
    counts = {c: 0 for c in cats}
    kinds: Dict[str, int] = {"too_wide": 0, "too_narrow": 0, "shifted": 0}
    confused_with: Dict[str, int] = {}
    examples: Dict[str, List[Dict[str, object]]] = {c: [] for c in cats}
    tp = n_pred = n_gold = 0
    for doc_id, text, pred, gold in rows:
        p_l = {s for s in pred if s[0] == label}
        g_l = {s for s in gold if s[0] == label}
        tp += len(p_l & g_l)
        n_pred += len(p_l)
        n_gold += len(g_l)
        for e in classify_span_errors(pred, gold, label):
            c = str(e["category"])
            counts[c] += 1
            if c == "boundary":
                kinds[str(e["kind"])] += 1
            elif c.startswith("type_confusion"):
                other = e["gold"] if c == "type_confusion_pred" else e["pred"]
                confused_with[other[0]] = confused_with.get(other[0], 0) + 1  # type: ignore[index]
            if len(examples[c]) < max_examples:
                examples[c].append({
                    "doc": doc_id,
                    "pred": _snippet(text, e["pred"]),  # type: ignore[arg-type]
                    "gold": _snippet(text, e["gold"]),  # type: ignore[arg-type]
                    **({"kind": e["kind"]} if c == "boundary" else {}),
                })
    fp = n_pred - tp
    fn = n_gold - tp
    # every exact FP/FN is explained by exactly one category
    assert fp == counts["boundary"] + counts["type_confusion_pred"] + counts["spurious"]
    assert fn == counts["boundary"] + counts["type_confusion_gold"] + counts["missed"]
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gold if n_gold else 0.0
    return {
        "label": label,
        "gold": n_gold,
        "pred": n_pred,
        "tp_exact": tp,
        "fp_exact": fp,
        "fn_exact": fn,
        "F1_exact": round(2 * p * r / (p + r), 4) if p + r else 0.0,
        "error_counts": counts,
        "boundary_kinds": kinds,
        "type_confusion_other_label": dict(sorted(confused_with.items())),
        "share_of_exact_errors": {c: round(v / max(1, fp + fn), 4) for c, v in
                                  {"boundary": 2 * counts["boundary"],
                                   "type_confusion": counts["type_confusion_pred"] + counts["type_confusion_gold"],
                                   "missed": counts["missed"], "spurious": counts["spurious"]}.items()},
        "examples": examples,
    }


def wlp_to_gliner_records(
    folder: Path | str,
    prompts: Mapping[str, str] = LABEL_PROMPTS,
) -> Tuple[List[Dict[str, object]], Dict[str, int]]:
    """Convert a WLP BRAT folder into GLiNER records, one per non-empty line.

    Tokens come from :func:`tokenize_protocol_lines`, which splits ``37°C``
    into ``37 ° C`` so every WLP boundary falls on a token edge. Spans that
    still do not align (or cross a line) are counted in ``unaligned``.
    """
    docs, _ = _load_brat_documents(folder, labels=list(prompts))
    records: List[Dict[str, object]] = []
    stats = {"documents": len(docs), "records": 0, "spans": 0, "unaligned": 0}
    for _, text, gold in docs:
        placed: Set[Span] = set()
        for toks in tokenize_protocol_lines(text):
            starts = {s: i for i, (_, s, _) in enumerate(toks)}
            ends = {e: i for i, (_, _, e) in enumerate(toks)}
            ner = []
            for lbl, s, e in sorted(gold, key=lambda x: (x[1], x[2])):
                if s in starts and e in ends and starts[s] <= ends[e]:
                    ner.append([starts[s], ends[e], prompts[lbl]])
                    placed.add((lbl, s, e))
            records.append({"tokenized_text": [w for w, _, _ in toks], "ner": ner})
        stats["spans"] += len(placed)
        stats["unaligned"] += len(gold - placed)
    stats["records"] = len(records)
    return records, stats


class GlinerSpanExtractor:
    """WLP span extractor backed by a GLiNER-style prompt-conditioned span classifier."""

    def __init__(self, model, *, prompts: Mapping[str, str] = LABEL_PROMPTS, threshold: float = 0.5,
                 flat_ner: bool = True):
        self.model = model
        self.prompts = dict(prompts)
        self.labels = tuple(self.prompts)
        self._by_prompt = {v.lower(): k for k, v in self.prompts.items()}
        self.threshold = float(threshold)
        self.flat_ner = bool(flat_ner)

    @classmethod
    def from_pretrained(cls, name_or_path: str, **kwargs) -> "GlinerSpanExtractor":
        try:
            from gliner import GLiNER  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("pip install gliner to load GLiNER checkpoints") from exc
        return cls(GLiNER.from_pretrained(name_or_path), **kwargs)

    def find_spans(self, text: str) -> Set[Span]:
        spans: Set[Span] = set()
        prompts = list(self.prompts.values())
        for off, line in _line_offsets(text):
            for ent in self.model.predict_entities(line, prompts, threshold=self.threshold, flat_ner=self.flat_ner):
                lbl = self._by_prompt.get(str(ent["label"]).lower())
                s, e = int(ent["start"]), int(ent["end"])
                if lbl is None or not 0 <= s < e <= len(line):
                    continue
                # trim whitespace so offsets match BRAT conventions
                while s < e and line[s].isspace():
                    s += 1
                while e > s and line[e - 1].isspace():
                    e -= 1
                if s < e:
                    spans.add((lbl, off + s, off + e))
        return spans

    def parse_quantities(self, text: str) -> List[ParsedQuantity]:
        ordered = sorted(self.find_spans(text), key=lambda item: (item[1], item[2], item[0]))
        return [_normalize_span(lbl, s, e, text[s:e]) for lbl, s, e in ordered]


def select_threshold_on_dev(
    extractor: GlinerSpanExtractor,
    dev_folder: Path | str,
    thresholds: Sequence[float] = (0.3, 0.4, 0.5, 0.6, 0.7),
) -> Tuple[float, List[Dict[str, float]]]:
    """Pick the decision threshold with the best dev micro exact F1 (ties: overlap F1, then higher threshold)."""
    history = []
    best_key, best_t = None, float(thresholds[0])
    for t in thresholds:
        extractor.threshold = float(t)
        res = evaluate_extractor_folder(extractor, dev_folder)
        micro = res["micro"]  # type: ignore[index]
        row = {"threshold": float(t), "dev_micro_f1_exact": round(float(micro["F1_exact"]), 4),
               "dev_micro_f1_overlap": round(float(micro["F1_overlap"]), 4)}
        history.append(row)
        key = (row["dev_micro_f1_exact"], row["dev_micro_f1_overlap"], t)
        if best_key is None or key > best_key:
            best_key, best_t = key, float(t)
    extractor.threshold = best_t
    return best_t, history


def cross_extractor_agreement(texts: Sequence[str], a, b, labels: Sequence[str] = CORE_LABELS) -> Dict[str, object]:
    """Exact / overlap agreement F1 between two extractors on unlabeled texts (e.g. BioProBench PQA)."""
    exact = over = n_a = n_b = 0
    for t in texts:
        sa = {s for s in a.find_spans(t) if s[0] in labels}
        sb = {s for s in b.find_spans(t) if s[0] in labels}
        n_a += len(sa)
        n_b += len(sb)
        exact += len(sa & sb)
        for lbl in labels:
            over += count_overlap_matches([s for s in sa if s[0] == lbl], [s for s in sb if s[0] == lbl])
    denom = n_a + n_b
    return {
        "n_texts": len(texts),
        "spans_a": n_a,
        "spans_b": n_b,
        "agreement_f1_exact": round(2.0 * exact / denom, 4) if denom else 1.0,
        "agreement_f1_overlap": round(2.0 * over / denom, 4) if denom else 1.0,
    }


def seed_summary(values: Sequence[float]) -> Dict[str, float]:
    """Mean and sample standard deviation across seeds."""
    vals = [float(v) for v in values]
    return {"mean": round(statistics.fmean(vals), 4),
            "std": round(statistics.stdev(vals), 4) if len(vals) > 1 else 0.0,
            "n_seeds": len(vals)}


__all__ = [
    "LABEL_PROMPTS",
    "GlinerSpanExtractor",
    "classify_span_errors",
    "cross_extractor_agreement",
    "error_breakdown",
    "evaluate_extractor_folder",
    "predict_folder",
    "seed_summary",
    "select_threshold_on_dev",
    "train_text_hashes",
    "wlp_to_gliner_records",
]
