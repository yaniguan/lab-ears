"""Structured sequence-labeling protocol span extractors for `lab-ears` (Layer L2)."""

from __future__ import annotations

from protocol.learned_tagger import (
    CORE_LABELS,
    TAGGER_BUNDLE_SCHEMA,
    LinearChainSpanTagger,
    evaluate_external_jsonl,
    load_tagger_bundle,
    save_tagger_bundle,
    select_hyperparameters_on_dev,
    tokenize_protocol_lines,
)

__all__ = [
    "CORE_LABELS",
    "TAGGER_BUNDLE_SCHEMA",
    "LinearChainSpanTagger",
    "TransformerBioesCrfTagger",
    "evaluate_external_jsonl",
    "load_tagger_bundle",
    "save_tagger_bundle",
    "select_hyperparameters_on_dev",
    "tokenize_protocol_lines",
]


def __getattr__(name: str):
    if name == "TransformerBioesCrfTagger":
        from protocol.neural_tagger import TransformerBioesCrfTagger

        return TransformerBioesCrfTagger
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
