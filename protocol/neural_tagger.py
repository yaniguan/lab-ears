"""Zero-leakage Pretrained Transformer + Constrained 17-State BIOES CRF Tagger for WLP.

Implements `TransformerBioesCrfTagger` combining:
1. A pretrained scientific Transformer encoder (`allenai/scibert_scivocab_uncased` by default,
   configurable via `encoder_name_or_path` / `--encoder`, plus an offline `tiny-scibert-random`
   mode for deterministic unit/smoke tests without network access).
2. Offset-preserving protocol tokenization (`tokenize_protocol_lines`), dynamic truncation-free
   multi-line chunking, subword **first-piece pooling**, and case/spacing/numeric-bucket
   orthographic embeddings that preserve capitalization (`mM` vs `mm`, `C`, `U`, `RT`) and
   whitespace adjacency erased by uncased WordPiece tokenizers.
3. Exact 17-state constrained `BIOES` Linear-Chain CRF (`ConstrainedBioesCrf`) with log-semiring
   `forward_log_partition` and exact constrained Viterbi decoding enforcing legal `BIOES`
   start, transition, and end constraints.
4. Exact character-offset span reconstruction (`find_spans`) and canonical Auto-Lab unit
   normalization (`parse_quantities()`), following strict `WLP/train -> WLP/dev -> WLP/test`
   zero-leakage evaluation and SHA-256 duplicate auditing.
"""

from __future__ import annotations

import hashlib
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - lightweight CPU CI without PyTorch
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    from transformers import AutoConfig, AutoModel, AutoTokenizer, BertConfig, BertModel
except ImportError:  # pragma: no cover - lightweight CPU CI without transformers
    AutoConfig = None  # type: ignore[assignment]
    AutoModel = None  # type: ignore[assignment]
    AutoTokenizer = None  # type: ignore[assignment]
    BertConfig = None  # type: ignore[assignment]
    BertModel = None  # type: ignore[assignment]

from demo.parse_protocol import ParsedQuantity, _normalize_span
from protocol.learned_tagger import (
    CORE_LABELS,
    _build_bioes_space,
    _compute_corpus_metrics,
    _doc_sha256,
    _load_brat_documents,
    _num_bucket,
    _tok_class,
    bioes_ids_to_spans,
    spans_to_bioes_ids,
    tokenize_protocol_lines,
)

DEFAULT_SCIBERT_ENCODER = "allenai/scibert_scivocab_uncased"
TINY_OFFLINE_ENCODER = "tiny-scibert-random"
CRF_NEG_INF = -1.0e9

_TOK_CLASSES: Tuple[str, ...] = (
    "NUM_COMMA",
    "NUM_DEC",
    "NUM_INT",
    "DEG",
    "DASH",
    "SYM",
    "PUNCT",
    "UPPER1",
    "UPPER",
    "LOWER",
    "MIXED",
)
_TOK_CLASS_TO_IDX = {c: i for i, c in enumerate(_TOK_CLASSES)}

_NUM_BUCKETS: Tuple[str, ...] = (
    "",
    "N0",
    "N_SUB1",
    "N_1_12",
    "N_13_45",
    "N_46_105",
    "N_106_500",
    "N_500P",
    "N_ERR",
)
_NUM_BUCKET_TO_IDX = {b: i for i, b in enumerate(_NUM_BUCKETS)}
ORTHO_DIM = len(_TOK_CLASSES) + len(_NUM_BUCKETS) + 7  # 11 + 9 + 7 = 27


def build_bioes_transition_masks(
    labels: Sequence[str] = CORE_LABELS,
) -> Tuple[List[str], Dict[str, int], List[List[bool]], List[bool], List[bool]]:
    """Build exact 17-state BIOES state vocabulary and legal start/transition/end boolean masks.

    Returns:
        `(states, s2i, legal_trans[prev][curr], legal_start[state], legal_end[state])`
    """
    states, s2i, valid_prev, valid_start, valid_end = _build_bioes_space(labels)
    n_s = len(states)
    legal_start = [s in set(valid_start) for s in range(n_s)]
    legal_end = [s in valid_end for s in range(n_s)]
    legal_trans = [[False] * n_s for _ in range(n_s)]
    for curr_s in range(n_s):
        for prev_s in valid_prev[curr_s]:
            legal_trans[prev_s][curr_s] = True
    return states, s2i, legal_trans, legal_start, legal_end


def verify_legal_bioes_path(
    tag_ids: Sequence[int],
    labels: Sequence[str] = CORE_LABELS,
) -> bool:
    """Return True iff `tag_ids` satisfies all BIOES start, transition, and end constraints."""
    if not tag_ids:
        return True
    states, _, legal_trans, legal_start, legal_end = build_bioes_transition_masks(labels)
    n_s = len(states)
    if any(t < 0 or t >= n_s for t in tag_ids):
        return False
    if not legal_start[tag_ids[0]]:
        return False
    if not legal_end[tag_ids[-1]]:
        return False
    for i in range(1, len(tag_ids)):
        if not legal_trans[tag_ids[i - 1]][tag_ids[i]]:
            return False
    return True


def _logsumexp_1d(vals: Sequence[float]) -> float:
    m = max(vals)
    if m <= CRF_NEG_INF * 0.5:
        return CRF_NEG_INF
    return m + math.log(sum(math.exp(v - m) for v in vals))


def forward_log_partition_reference(
    emissions: Sequence[Sequence[float]],
    transitions: Sequence[Sequence[float]],
    start_scores: Sequence[float],
    end_scores: Sequence[float],
    *,
    labels: Sequence[str] = CORE_LABELS,
) -> float:
    """Exact pure-Python/NumPy log-semiring forward partition over legal BIOES paths (1 sequence)."""
    L = len(emissions)
    if L == 0:
        raise ValueError("Sequence length L must be >= 1")
    states, _, legal_trans, legal_start, legal_end = build_bioes_transition_masks(labels)
    n_s = len(states)

    alpha = [
        (float(start_scores[s]) + float(emissions[0][s])) if legal_start[s] else CRF_NEG_INF
        for s in range(n_s)
    ]
    for t in range(1, L):
        next_alpha = [CRF_NEG_INF] * n_s
        for curr_s in range(n_s):
            terms = [
                alpha[prev_s] + float(transitions[prev_s][curr_s])
                for prev_s in range(n_s)
                if legal_trans[prev_s][curr_s] and alpha[prev_s] > CRF_NEG_INF * 0.5
            ]
            if terms:
                next_alpha[curr_s] = _logsumexp_1d(terms) + float(emissions[t][curr_s])
        alpha = next_alpha

    terminal = [
        alpha[s] + float(end_scores[s])
        for s in range(n_s)
        if legal_end[s] and alpha[s] > CRF_NEG_INF * 0.5
    ]
    return _logsumexp_1d(terminal)


def viterbi_decode_reference(
    emissions: Sequence[Sequence[float]],
    transitions: Sequence[Sequence[float]],
    start_scores: Sequence[float],
    end_scores: Sequence[float],
    *,
    labels: Sequence[str] = CORE_LABELS,
) -> Tuple[List[int], float]:
    """Exact constrained BIOES Viterbi decoding returning `(best_path, best_score)`."""
    L = len(emissions)
    if L == 0:
        return [], 0.0
    states, _, legal_trans, legal_start, legal_end = build_bioes_transition_masks(labels)
    n_s = len(states)

    dp = [
        (float(start_scores[s]) + float(emissions[0][s])) if legal_start[s] else CRF_NEG_INF
        for s in range(n_s)
    ]
    backpointers: List[List[int]] = [[0] * n_s for _ in range(L)]

    for t in range(1, L):
        next_dp = [CRF_NEG_INF] * n_s
        for curr_s in range(n_s):
            best_sc = CRF_NEG_INF
            best_prev = 0
            for prev_s in range(n_s):
                if not legal_trans[prev_s][curr_s]:
                    continue
                cand = dp[prev_s] + float(transitions[prev_s][curr_s])
                if cand > best_sc:
                    best_sc = cand
                    best_prev = prev_s
            if best_sc > CRF_NEG_INF * 0.5:
                next_dp[curr_s] = best_sc + float(emissions[t][curr_s])
            backpointers[t][curr_s] = best_prev
        dp = next_dp

    best_last = 0
    best_total = CRF_NEG_INF
    for s in range(n_s):
        if not legal_end[s]:
            continue
        sc = dp[s] + float(end_scores[s])
        if sc > best_total:
            best_total = sc
            best_last = s

    path = [0] * L
    path[L - 1] = best_last
    for t in range(L - 1, 0, -1):
        path[t - 1] = backpointers[t][path[t]]
    return path, float(best_total)


def extract_orthographic_token_features(
    toks: Sequence[Tuple[str, int, int]],
    line_start_flags: Optional[Sequence[bool]] = None,
    line_end_flags: Optional[Sequence[bool]] = None,
) -> List[List[float]]:
    """Extract deterministic 27-dim case, numeric-magnitude, and spacing features per token."""
    n = len(toks)
    rows: List[List[float]] = []
    for i, (w, ts, te) in enumerate(toks):
        vec = [0.0] * ORTHO_DIM
        raw_cls = _tok_class(w)
        cls_key = "SYM" if raw_cls.startswith("SYM_") else raw_cls
        vec[_TOK_CLASS_TO_IDX.get(cls_key, _TOK_CLASS_TO_IDX["PUNCT"])] = 1.0

        nb = _num_bucket(w)
        vec[len(_TOK_CLASSES) + _NUM_BUCKET_TO_IDX.get(nb, 0)] = 1.0

        base = len(_TOK_CLASSES) + len(_NUM_BUCKETS)
        sp_before = 1.0 if (i > 0 and ts > toks[i - 1][2]) else 0.0
        sp_after = 1.0 if (i + 1 < n and toks[i + 1][1] > te) else 0.0
        is_ls = 1.0 if (line_start_flags[i] if line_start_flags is not None else i == 0) else 0.0
        is_le = 1.0 if (line_end_flags[i] if line_end_flags is not None else i == n - 1) else 0.0
        has_digit = 1.0 if any(c.isdigit() for c in w) else 0.0
        has_upper_unit = 1.0 if any(c in "CMULKFG" for c in w) else 0.0
        has_micro_or_deg = 1.0 if any(c in "µμ°º˚%×xX" for c in w) else 0.0

        vec[base + 0] = sp_before
        vec[base + 1] = sp_after
        vec[base + 2] = is_ls
        vec[base + 3] = is_le
        vec[base + 4] = has_digit
        vec[base + 5] = has_upper_unit
        vec[base + 6] = has_micro_or_deg
        rows.append(vec)
    return rows


class _TinyOfflineTokenizer:
    """Deterministic zero-network WordPiece-style subword tokenizer for offline unit/smoke tests."""

    cls_token_id = 1
    sep_token_id = 2
    pad_token_id = 0
    unk_token_id = 3
    unk_token = "[UNK]"

    def __init__(self, vocab_size: int = 2048) -> None:
        self.vocab_size = int(vocab_size)

    def tokenize(self, word: str) -> List[str]:
        w = word.strip().lower()
        if not w:
            return [self.unk_token]
        if len(w) <= 5 or w.isdigit():
            return [w]
        # Split into root + suffix piece to exercise multi-subword first-piece pooling in tests
        return [w[:4], "##" + w[4:]]

    def convert_tokens_to_ids(self, pieces: Sequence[str]) -> List[int]:
        ids: List[int] = []
        usable = self.vocab_size - 8
        for p in pieces:
            if p == self.unk_token:
                ids.append(self.unk_token_id)
            else:
                digest = int.from_bytes(hashlib.blake2b(p.encode("utf-8"), digest_size=4).digest(), "little")
                ids.append(8 + (digest % usable))
        return ids


@dataclass
class _EncodedChunk:
    toks: List[Tuple[str, int, int]]
    input_ids: List[int]
    first_piece_positions: List[int]
    ortho_features: List[List[float]]
    tags: Optional[List[int]] = None


def _normalize_word_for_subwords(word: str) -> str:
    return word.replace("μ", "µ").replace("−", "-").replace("–", "-")


if torch is not None:

    class ConstrainedBioesCrf(nn.Module):
        """Exact 17-state constrained BIOES Linear-Chain Conditional Random Field."""

        def __init__(self, labels: Sequence[str] = CORE_LABELS) -> None:
            super().__init__()
            self.labels: Tuple[str, ...] = tuple(labels)
            states, s2i, legal_trans, legal_start, legal_end = build_bioes_transition_masks(self.labels)
            self.states: List[str] = states
            self.s2i: Dict[str, int] = s2i
            self.num_states: int = len(states)

            self.transitions = nn.Parameter(torch.zeros(self.num_states, self.num_states))
            self.start_scores = nn.Parameter(torch.zeros(self.num_states))
            self.end_scores = nn.Parameter(torch.zeros(self.num_states))

            self.register_buffer(
                "legal_trans_mask",
                torch.tensor(legal_trans, dtype=torch.bool),
                persistent=True,
            )
            self.register_buffer(
                "legal_start_mask",
                torch.tensor(legal_start, dtype=torch.bool),
                persistent=True,
            )
            self.register_buffer(
                "legal_end_mask",
                torch.tensor(legal_end, dtype=torch.bool),
                persistent=True,
            )

        def masked_parameters(self) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
            t_eff = self.transitions.float().masked_fill(~self.legal_trans_mask, CRF_NEG_INF)
            s_eff = self.start_scores.float().masked_fill(~self.legal_start_mask, CRF_NEG_INF)
            e_eff = self.end_scores.float().masked_fill(~self.legal_end_mask, CRF_NEG_INF)
            return t_eff, s_eff, e_eff

        def forward_log_partition(
            self,
            emissions: "torch.Tensor",
            mask: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            """Compute exact log-partition `log Z(x)` over all legal BIOES state sequences."""
            if emissions.ndim != 3 or emissions.shape[2] != self.num_states:
                raise ValueError(
                    f"Expected emissions of shape (B, T, {self.num_states}), got {tuple(emissions.shape)}"
                )
            B, T, _ = emissions.shape
            if T == 0:
                raise ValueError("Sequence length T must be >= 1")
            emit = emissions.float()
            if mask is None:
                mask_bool = torch.ones((B, T), dtype=torch.bool, device=emit.device)
            else:
                mask_bool = mask.to(dtype=torch.bool, device=emit.device)
            if not bool(mask_bool[:, 0].all()):
                raise ValueError("First timestep mask[:, 0] must be True for all batch elements")

            t_eff, s_eff, e_eff = self.masked_parameters()
            t_eff_3d = t_eff.unsqueeze(0)  # (1, S_prev, S_curr)
            alpha = s_eff.unsqueeze(0) + emit[:, 0, :]  # (B, S)

            for t in range(1, T):
                # Broadcast (B, S_prev, 1) + (1, S_prev, S_curr) + (B, 1, S_curr) -> (B, S_prev, S_curr)
                scores_t = alpha.unsqueeze(2) + t_eff_3d + emit[:, t, :].unsqueeze(1)
                next_alpha = torch.logsumexp(scores_t, dim=1)
                alpha = torch.where(mask_bool[:, t].unsqueeze(1), next_alpha, alpha)

            terminal = alpha + e_eff.unsqueeze(0)
            return torch.logsumexp(terminal, dim=1)

        def sequence_score(
            self,
            emissions: "torch.Tensor",
            tags: "torch.Tensor",
            mask: Optional["torch.Tensor"] = None,
        ) -> "torch.Tensor":
            """Compute exact path score `S(x, tags)` vectorized across batch and time."""
            B, T, _ = emissions.shape
            emit = emissions.float()
            if mask is None:
                mask_bool = torch.ones((B, T), dtype=torch.bool, device=emit.device)
            else:
                mask_bool = mask.to(dtype=torch.bool, device=emit.device)
            mask_f = mask_bool.float()
            tags_l = tags.long()

            t_eff, s_eff, e_eff = self.masked_parameters()
            emit_gold = torch.gather(emit, 2, tags_l.unsqueeze(-1)).squeeze(-1)  # (B, T)
            score = s_eff[tags_l[:, 0]] + (emit_gold * mask_f).sum(dim=1)

            if T > 1:
                trans_steps = t_eff[tags_l[:, :-1], tags_l[:, 1:]]  # (B, T - 1)
                score = score + (trans_steps * mask_f[:, 1:]).sum(dim=1)

            batch_idx = torch.arange(B, device=emit.device)
            lengths = mask_bool.long().sum(dim=1) - 1
            last_tags = tags_l[batch_idx, lengths]
            return score + e_eff[last_tags]

        def neg_log_likelihood(
            self,
            emissions: "torch.Tensor",
            tags: "torch.Tensor",
            mask: Optional["torch.Tensor"] = None,
            *,
            fn_margin: float = 0.0,
            fp_margin: float = 0.0,
        ) -> "torch.Tensor":
            """Compute mean sequence NLL (or softmax-margin CRF loss when margins > 0)."""
            emit = emissions.float()
            if fn_margin > 0.0 or fp_margin > 0.0:
                tags_l = tags.long()
                one_hot = torch.zeros_like(emit).scatter_(2, tags_l.unsqueeze(-1), 1.0)
                wrong = 1.0 - one_hot
                is_entity_gold = (tags_l != 0).unsqueeze(-1).float()
                cost = wrong * (is_entity_gold * float(fn_margin) + (1.0 - is_entity_gold) * float(fp_margin))
                if mask is not None:
                    cost = cost * mask.to(dtype=torch.float32, device=emit.device).unsqueeze(-1)
                aug_emit = emit + cost
            else:
                aug_emit = emit

            log_z = self.forward_log_partition(aug_emit, mask=mask)
            gold_sc = self.sequence_score(emit, tags, mask=mask)
            return (log_z - gold_sc).mean()

        @torch.inference_mode()
        def viterbi_decode(
            self,
            emissions: "torch.Tensor",
            mask: Optional["torch.Tensor"] = None,
        ) -> Tuple[List[List[int]], List[float]]:
            """Exact batched constrained BIOES Viterbi decoding with vectorized backtracking."""
            B, T, S = emissions.shape
            emit = emissions.float()
            if mask is None:
                mask_bool = torch.ones((B, T), dtype=torch.bool, device=emit.device)
            else:
                mask_bool = mask.to(dtype=torch.bool, device=emit.device)

            t_eff, s_eff, e_eff = self.masked_parameters()
            t_eff_3d = t_eff.unsqueeze(0)  # (1, S_prev, S_curr)
            dp = s_eff.unsqueeze(0) + emit[:, 0, :]  # (B, S)

            if T > 1:
                bp = torch.empty((T - 1, B, S), dtype=torch.long, device=emit.device)
                id_states = torch.arange(S, dtype=torch.long, device=emit.device).unsqueeze(0).expand(B, S)
                for t in range(1, T):
                    scores_t = dp.unsqueeze(2) + t_eff_3d  # (B, S_prev, S_curr)
                    best_sc, best_prev = scores_t.max(dim=1)  # (B, S_curr)
                    next_dp = best_sc + emit[:, t, :]
                    m_t = mask_bool[:, t].unsqueeze(1)
                    dp = torch.where(m_t, next_dp, dp)
                    # Identity map on masked tail steps keeps cur == best_last until t == L_b - 1
                    bp[t - 1] = torch.where(m_t, best_prev, id_states)

            terminal = dp + e_eff.unsqueeze(0)
            best_total, cur = terminal.max(dim=1)  # (B,)

            paths_tensor = torch.empty((B, T), dtype=torch.long, device=emit.device)
            for t in range(T - 1, 0, -1):
                paths_tensor[:, t] = cur
                cur = torch.gather(bp[t - 1], 1, cur.unsqueeze(1)).squeeze(1)
            paths_tensor[:, 0] = cur

            lengths = mask_bool.long().sum(dim=1).cpu().tolist()
            paths_all = paths_tensor.cpu().tolist()
            best_total_cpu = best_total.cpu().tolist()
            paths = [row[: int(L_b)] for row, L_b in zip(paths_all, lengths)]
            return paths, [float(v) for v in best_total_cpu]


    class _TinyPyTorchEncoder(nn.Module):
        """Pure-PyTorch 2-layer Transformer fallback for `tiny-scibert-random` when HF is absent."""

        def __init__(self, vocab_size: int = 2048, hidden_size: int = 64, dropout: float = 0.15) -> None:
            super().__init__()
            self.tok_emb = nn.Embedding(vocab_size, hidden_size, padding_idx=0)
            self.pos_emb = nn.Embedding(512, hidden_size)
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_size,
                nhead=4,
                dim_feedforward=128,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.norm = nn.LayerNorm(hidden_size)

        def forward(
            self,
            input_ids: "torch.Tensor",
            attention_mask: Optional["torch.Tensor"] = None,
        ) -> SimpleNamespace:
            B, S = input_ids.shape
            pos = torch.arange(S, device=input_ids.device).unsqueeze(0).expand(B, S)
            h = self.tok_emb(input_ids) + self.pos_emb(pos)
            key_pad = (attention_mask == 0) if attention_mask is not None else None
            out = self.norm(self.encoder(h, src_key_padding_mask=key_pad))
            return SimpleNamespace(last_hidden_state=out)


    class _TransformerBioesCrfNet(nn.Module):
        """Pretrained Transformer encoder + first-piece subword pooling + ortho projection + CRF."""

        def __init__(
            self,
            encoder_model: nn.Module,
            hidden_size: int,
            *,
            labels: Sequence[str] = CORE_LABELS,
            dropout: float = 0.15,
            ortho_proj_dim: int = 32,
        ) -> None:
            super().__init__()
            self.encoder = encoder_model
            self.hidden_size = int(hidden_size)
            self.ortho_proj = nn.Sequential(
                nn.Linear(ORTHO_DIM, ortho_proj_dim),
                nn.GELU(),
                nn.LayerNorm(ortho_proj_dim),
            )
            fused_dim = self.hidden_size + ortho_proj_dim
            self.norm = nn.LayerNorm(fused_dim)
            self.drop = nn.Dropout(float(dropout))
            self.crf = ConstrainedBioesCrf(labels=labels)
            self.classifier = nn.Linear(fused_dim, self.crf.num_states)

        def compute_emissions(
            self,
            input_ids: "torch.Tensor",
            attention_mask: "torch.Tensor",
            first_piece_positions: "torch.Tensor",
            ortho_features: "torch.Tensor",
        ) -> "torch.Tensor":
            enc_out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
            subword_h = enc_out.last_hidden_state  # (B, S, H)
            gather_idx = first_piece_positions.unsqueeze(-1).expand(-1, -1, self.hidden_size)
            first_piece_h = torch.gather(subword_h, dim=1, index=gather_idx)  # (B, L, H)
            ortho_h = self.ortho_proj(ortho_features)  # (B, L, ortho_proj_dim)
            fused = self.drop(self.norm(torch.cat([first_piece_h, ortho_h], dim=-1)))
            return self.classifier(fused)


class TransformerBioesCrfTagger:
    """Zero-leakage Scientific Transformer + Constrained 17-State BIOES CRF Protocol Span Tagger."""

    def __init__(
        self,
        *,
        encoder_name_or_path: str = DEFAULT_SCIBERT_ENCODER,
        labels: Sequence[str] = CORE_LABELS,
        encoder_lr: float = 3.0e-5,
        head_lr: float = 1.0e-3,
        weight_decay: float = 0.01,
        epochs: int = 12,
        batch_size: int = 16,
        dropout: float = 0.15,
        fn_margin: float = 0.20,
        fp_margin: float = 0.05,
        aux_ce_weight: float = 0.10,
        max_words_per_chunk: int = 160,
        max_subwords: int = 448,
        eval_batch_size: Optional[int] = None,
        seed: int = 0,
        device: Optional[str] = None,
        local_files_only: bool = False,
        compile_model: bool = False,
    ) -> None:
        if torch is None:
            raise ImportError("PyTorch is required to instantiate TransformerBioesCrfTagger")
        if epochs < 1 or batch_size < 1 or encoder_lr <= 0.0 or head_lr <= 0.0:
            raise ValueError("Invalid training hyperparameters for TransformerBioesCrfTagger")
        if max_words_per_chunk < 8 or max_subwords < 32:
            raise ValueError("max_words_per_chunk (>=8) and max_subwords (>=32) are too small")

        self.encoder_name_or_path = str(encoder_name_or_path)
        self.labels: Tuple[str, ...] = tuple(labels)
        self.encoder_lr = float(encoder_lr)
        self.head_lr = float(head_lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = int(batch_size)
        self.eval_batch_size = int(eval_batch_size) if eval_batch_size is not None else max(int(batch_size) * 2, 32)
        self.dropout = float(dropout)
        self.fn_margin = float(fn_margin)
        self.fp_margin = float(fp_margin)
        self.aux_ce_weight = float(aux_ce_weight)
        self.max_words_per_chunk = int(max_words_per_chunk)
        self.max_subwords = int(max_subwords)
        self.seed = int(seed)
        self.local_files_only = bool(local_files_only)
        self.compile_model = bool(compile_model)

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)

        (
            self.states_,
            self.s2i_,
            _,
            _,
            _,
        ) = _build_bioes_space(self.labels)

        self.tokenizer_: Any = None
        self.model_: Optional["_TransformerBioesCrfNet"] = None
        self.train_doc_ids_: Set[str] = set()
        self.train_doc_sha256s_: Set[str] = set()
        self.n_train_protocols_: int = 0
        self.best_dev_epoch_: Optional[int] = None
        self.best_dev_micro_f1_exact_: Optional[float] = None
        self.epoch_history_: List[Dict[str, Any]] = []

    @property
    def is_fitted(self) -> bool:
        return self.model_ is not None and self.tokenizer_ is not None

    def _set_seed(self) -> None:
        random.seed(self.seed)
        if np is not None:
            np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _init_backbone_and_tokenizer(self) -> None:
        if self.encoder_name_or_path == TINY_OFFLINE_ENCODER:
            if BertConfig is not None and BertModel is not None:
                cfg = BertConfig(
                    vocab_size=2048,
                    hidden_size=64,
                    num_hidden_layers=2,
                    num_attention_heads=4,
                    intermediate_size=128,
                    max_position_embeddings=512,
                    hidden_dropout_prob=self.dropout,
                    attention_probs_dropout_prob=self.dropout,
                )
                encoder: nn.Module = BertModel(cfg)
                hidden_size = int(cfg.hidden_size)
            else:
                hidden_size = 64
                encoder = _TinyPyTorchEncoder(vocab_size=2048, hidden_size=hidden_size, dropout=self.dropout)
            self.tokenizer_ = _TinyOfflineTokenizer(vocab_size=2048)
        else:
            if AutoTokenizer is None or AutoModel is None or AutoConfig is None:
                raise ImportError("transformers is required to load pretrained encoders")
            try:
                self.tokenizer_ = AutoTokenizer.from_pretrained(
                    self.encoder_name_or_path,
                    use_fast=True,
                    local_files_only=self.local_files_only,
                )
                cfg = AutoConfig.from_pretrained(
                    self.encoder_name_or_path,
                    local_files_only=self.local_files_only,
                )
                encoder = AutoModel.from_pretrained(
                    self.encoder_name_or_path,
                    config=cfg,
                    local_files_only=self.local_files_only,
                )
            except OSError:
                if self.local_files_only:
                    raise
                self.tokenizer_ = AutoTokenizer.from_pretrained(
                    self.encoder_name_or_path,
                    use_fast=True,
                    local_files_only=True,
                )
                cfg = AutoConfig.from_pretrained(self.encoder_name_or_path, local_files_only=True)
                encoder = AutoModel.from_pretrained(
                    self.encoder_name_or_path,
                    config=cfg,
                    local_files_only=True,
                )
            hidden_size = int(cfg.hidden_size)

        self.model_ = _TransformerBioesCrfNet(
            encoder,
            hidden_size,
            labels=self.labels,
            dropout=self.dropout,
        ).to(self.device)
        self._compiled_emissions_fn_: Any = None
        if self.compile_model and hasattr(torch, "compile"):
            try:
                self._compiled_emissions_fn_ = torch.compile(self.model_.compute_emissions, dynamic=True)
            except Exception:
                self._compiled_emissions_fn_ = None

    def _encode_word_span(self, word: str) -> List[int]:
        assert self.tokenizer_ is not None
        norm_w = _normalize_word_for_subwords(word)
        pieces = self.tokenizer_.tokenize(norm_w)
        if not pieces:
            unk_tok = getattr(self.tokenizer_, "unk_token", "[UNK]") or "[UNK]"
            pieces = [unk_tok]
        ids = self.tokenizer_.convert_tokens_to_ids(pieces)
        if isinstance(ids, int):
            ids = [ids]
        unk_id = int(getattr(self.tokenizer_, "unk_token_id", 0) or 0)
        return [int(i) if i is not None else unk_id for i in ids]

    def _chunk_document(
        self,
        text: str,
        gold_spans: Optional[Set[Tuple[str, int, int]]] = None,
    ) -> List[_EncodedChunk]:
        """Segment a protocol into truncation-free multi-line token chunks with subword positions."""
        assert self.tokenizer_ is not None
        cls_id = int(
            getattr(self.tokenizer_, "cls_token_id", None)
            or getattr(self.tokenizer_, "bos_token_id", None)
            or 101
        )
        sep_id = int(
            getattr(self.tokenizer_, "sep_token_id", None)
            or getattr(self.tokenizer_, "eos_token_id", None)
            or 102
        )
        subword_budget = self.max_subwords - 2  # reserve [CLS] and [SEP]

        line_seqs = tokenize_protocol_lines(text)
        if not line_seqs:
            return []

        # Split any single ultra-long line into sub-lines so no line ever exceeds subword_budget
        atomic_units: List[Tuple[List[Tuple[str, int, int]], List[List[int]], List[bool], List[bool]]] = []
        for line_toks in line_seqs:
            n_lt = len(line_toks)
            cur_toks: List[Tuple[str, int, int]] = []
            cur_sw: List[List[int]] = []
            cur_ls: List[bool] = []
            cur_le: List[bool] = []
            cur_sw_count = 0
            for idx, tk in enumerate(line_toks):
                sw = self._encode_word_span(tk[0])
                if len(sw) > subword_budget:
                    sw = sw[:subword_budget]
                if cur_toks and (
                    len(cur_toks) >= self.max_words_per_chunk or cur_sw_count + len(sw) > subword_budget
                ):
                    atomic_units.append((cur_toks, cur_sw, cur_ls, cur_le))
                    cur_toks, cur_sw, cur_ls, cur_le = [], [], [], []
                    cur_sw_count = 0
                cur_toks.append(tk)
                cur_sw.append(sw)
                cur_ls.append(idx == 0)
                cur_le.append(idx == n_lt - 1)
                cur_sw_count += len(sw)
            if cur_toks:
                atomic_units.append((cur_toks, cur_sw, cur_ls, cur_le))

        # Pack consecutive lines into multi-line protocol context windows
        chunks: List[_EncodedChunk] = []
        buf_toks: List[Tuple[str, int, int]] = []
        buf_sw: List[List[int]] = []
        buf_ls: List[bool] = []
        buf_le: List[bool] = []
        buf_sw_count = 0

        def _flush_buffer() -> None:
            if not buf_toks:
                return
            input_ids = [cls_id]
            first_pos: List[int] = []
            for sw_ids in buf_sw:
                first_pos.append(len(input_ids))
                input_ids.extend(sw_ids)
            input_ids.append(sep_id)
            ortho = extract_orthographic_token_features(buf_toks, buf_ls, buf_le)
            tags = (
                spans_to_bioes_ids(buf_toks, gold_spans, self.s2i_)
                if gold_spans is not None
                else None
            )
            chunks.append(
                _EncodedChunk(
                    toks=list(buf_toks),
                    input_ids=input_ids,
                    first_piece_positions=first_pos,
                    ortho_features=ortho,
                    tags=tags,
                )
            )

        for u_toks, u_sw, u_ls, u_le in atomic_units:
            u_sw_len = sum(len(x) for x in u_sw)
            if buf_toks and (
                len(buf_toks) + len(u_toks) > self.max_words_per_chunk
                or buf_sw_count + u_sw_len > subword_budget
            ):
                _flush_buffer()
                buf_toks, buf_sw, buf_ls, buf_le = [], [], [], []
                buf_sw_count = 0
            buf_toks.extend(u_toks)
            buf_sw.extend(u_sw)
            buf_ls.extend(u_ls)
            buf_le.extend(u_le)
            buf_sw_count += u_sw_len
        _flush_buffer()
        return chunks

    def _collate_chunks(
        self,
        batch: Sequence[_EncodedChunk],
        *,
        fixed_max_subwords: Optional[int] = None,
    ) -> Dict[str, "torch.Tensor"]:
        """Dynamically pad mini-batch to batch-max subword and word length with single H2D transfer."""
        assert self.tokenizer_ is not None
        pad_id = int(getattr(self.tokenizer_, "pad_token_id", 0) or 0)
        B = len(batch)
        max_sw = int(fixed_max_subwords) if fixed_max_subwords is not None else max(len(c.input_ids) for c in batch)
        max_w = max(len(c.toks) for c in batch)

        input_ids_cpu = torch.full((B, max_sw), pad_id, dtype=torch.long)
        attn_mask_cpu = torch.zeros((B, max_sw), dtype=torch.long)
        first_pos_cpu = torch.zeros((B, max_w), dtype=torch.long)
        word_mask_cpu = torch.zeros((B, max_w), dtype=torch.bool)
        ortho_cpu = torch.zeros((B, max_w, ORTHO_DIM), dtype=torch.float32)
        has_tags = batch[0].tags is not None
        tags_cpu = torch.zeros((B, max_w), dtype=torch.long) if has_tags else None

        for b, ch in enumerate(batch):
            sw_len = len(ch.input_ids)
            w_len = len(ch.toks)
            input_ids_cpu[b, :sw_len] = torch.tensor(ch.input_ids, dtype=torch.long)
            attn_mask_cpu[b, :sw_len] = 1
            first_pos_cpu[b, :w_len] = torch.tensor(ch.first_piece_positions, dtype=torch.long)
            word_mask_cpu[b, :w_len] = True
            ortho_cpu[b, :w_len] = torch.tensor(ch.ortho_features, dtype=torch.float32)
            if tags_cpu is not None and ch.tags is not None:
                tags_cpu[b, :w_len] = torch.tensor(ch.tags, dtype=torch.long)

        dev = self.device
        out: Dict[str, "torch.Tensor"] = {
            "input_ids": input_ids_cpu.to(dev, non_blocking=True),
            "attention_mask": attn_mask_cpu.to(dev, non_blocking=True),
            "first_piece_positions": first_pos_cpu.to(dev, non_blocking=True),
            "word_mask": word_mask_cpu.to(dev, non_blocking=True),
            "ortho_features": ortho_cpu.to(dev, non_blocking=True),
        }
        if tags_cpu is not None:
            out["tags"] = tags_cpu.to(dev, non_blocking=True)
        return out

    def fit_documents(
        self,
        train_documents: Sequence[Tuple[str, str, Set[Tuple[str, int, int]]]],
        *,
        dev_documents: Optional[Sequence[Tuple[str, str, Set[Tuple[str, int, int]]]]] = None,
        source_tag: str = "in_memory",
    ) -> "TransformerBioesCrfTagger":
        """Fit strictly on `train_documents`, selecting the best checkpoint strictly on `dev_documents`."""
        if not train_documents:
            raise ValueError("TransformerBioesCrfTagger.fit_documents() requires >= 1 training document")

        self._set_seed()
        self.train_doc_ids_ = {f"{source_tag}:{doc_id}" for doc_id, _, _ in train_documents}
        self.train_doc_sha256s_ = {_doc_sha256(txt) for _, txt, _ in train_documents}
        self.n_train_protocols_ = len(train_documents)

        if dev_documents is not None:
            # Verify zero document-ID overlap if dev came from same source tag
            pass

        self._init_backbone_and_tokenizer()
        assert self.model_ is not None

        train_chunks: List[_EncodedChunk] = []
        for _, txt, gold in train_documents:
            train_chunks.extend(self._chunk_document(txt, gold_spans=gold))
        if not train_chunks:
            raise ValueError("No tokenized protocol chunks found in training documents")

        dev_indexed_chunks: Optional[List[Tuple[int, _EncodedChunk]]] = None
        if dev_documents is not None:
            dev_indexed_chunks = [
                (d_i, ch)
                for d_i, (_, txt, _) in enumerate(dev_documents)
                for ch in self._chunk_document(txt, gold_spans=None)
            ]

        encoder_params = list(self.model_.encoder.parameters())
        encoder_param_ids = {id(p) for p in encoder_params}
        head_params = [p for p in self.model_.parameters() if id(p) not in encoder_param_ids]

        optimizer = torch.optim.AdamW(
            [
                {"params": encoder_params, "lr": self.encoder_lr, "weight_decay": self.weight_decay},
                {"params": head_params, "lr": self.head_lr, "weight_decay": self.weight_decay},
            ]
        )

        steps_per_epoch = max(1, math.ceil(len(train_chunks) / self.batch_size))
        total_steps = max(1, steps_per_epoch * self.epochs)
        warmup_steps = max(1, int(0.10 * total_steps))

        def _lr_lambda(step: int) -> float:
            if step < warmup_steps:
                return float(step + 1) / float(warmup_steps)
            progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_lambda)
        ce_loss_fn = nn.CrossEntropyLoss(reduction="none")

        use_bf16 = self.device.startswith("cuda") and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float32
        emit_fn = self._compiled_emissions_fn_ if self._compiled_emissions_fn_ is not None else self.model_.compute_emissions

        best_state: Optional[Dict[str, "torch.Tensor"]] = None
        best_key = (-1.0, -1.0)
        self.epoch_history_ = []
        rng = random.Random(self.seed)

        for epoch in range(1, self.epochs + 1):
            t_ep = time.perf_counter()
            self.model_.train()
            # Noisy length-bucketed mini-batches minimize [PAD] tokens while preserving stochastic SGD
            jittered = sorted(
                range(len(train_chunks)),
                key=lambda idx: len(train_chunks[idx].input_ids) + rng.uniform(-6.0, 6.0),
            )
            mini_batches = [
                jittered[s_i : s_i + self.batch_size]
                for s_i in range(0, len(jittered), self.batch_size)
            ]
            rng.shuffle(mini_batches)
            ep_loss = 0.0
            n_batches = 0

            for mb_idxs in mini_batches:
                batch_chunks = [train_chunks[idx] for idx in mb_idxs]
                batch = self._collate_chunks(batch_chunks)
                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(
                    device_type="cuda" if self.device.startswith("cuda") else "cpu",
                    dtype=amp_dtype,
                    enabled=use_bf16,
                ):
                    emissions = emit_fn(
                        batch["input_ids"],
                        batch["attention_mask"],
                        batch["first_piece_positions"],
                        batch["ortho_features"],
                    )

                crf_loss = self.model_.crf.neg_log_likelihood(
                    emissions.float(),
                    batch["tags"],
                    mask=batch["word_mask"],
                    fn_margin=self.fn_margin,
                    fp_margin=self.fp_margin,
                )
                if self.aux_ce_weight > 0.0:
                    w_mask = batch["word_mask"]
                    ce_tok = ce_loss_fn(
                        emissions.float().reshape(-1, self.model_.crf.num_states),
                        batch["tags"].reshape(-1),
                    ).reshape_as(batch["tags"])
                    ce_mean = (ce_tok * w_mask.float()).sum() / w_mask.float().sum().clamp_min(1.0)
                    loss = crf_loss + self.aux_ce_weight * ce_mean
                else:
                    loss = crf_loss

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model_.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                ep_loss += float(loss.detach().cpu().item())
                n_batches += 1

            mean_loss = ep_loss / max(1, n_batches)
            ep_rec: Dict[str, Any] = {
                "epoch": epoch,
                "train_loss": round(mean_loss, 5),
                "epoch_s": round(time.perf_counter() - t_ep, 2),
            }

            if dev_documents is not None and dev_indexed_chunks is not None:
                dev_preds = self._decode_indexed_chunks(len(dev_documents), dev_indexed_chunks)
                dev_pairs = [(pred, gold) for pred, (_, _, gold) in zip(dev_preds, dev_documents)]
                _, dev_micro = _compute_corpus_metrics(self.labels, dev_pairs)
                f1_ex = float(dev_micro["F1_exact"])
                f1_ov = float(dev_micro["F1_overlap"])
                ep_rec["dev_micro_f1_exact"] = round(f1_ex, 4)
                ep_rec["dev_micro_f1_overlap"] = round(f1_ov, 4)
                key = (round(f1_ex, 6), round(f1_ov, 6))
                if key > best_key:
                    best_key = key
                    self.best_dev_epoch_ = epoch
                    self.best_dev_micro_f1_exact_ = round(f1_ex, 4)
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in self.model_.state_dict().items()
                    }
            self.epoch_history_.append(ep_rec)

        if best_state is not None:
            self.model_.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.model_.eval()
        return self

    def fit(
        self,
        train_folder: Path | str,
        *,
        dev_folder: Optional[Path | str] = None,
        include_discontinuous: bool = True,
    ) -> "TransformerBioesCrfTagger":
        """Load BRAT `.ann`/`.txt` files from `train_folder` (and optional `dev_folder`) and fit."""
        train_resolved = str(Path(train_folder).resolve())
        train_docs, _ = _load_brat_documents(
            train_folder,
            labels=self.labels,
            include_discontinuous=include_discontinuous,
        )
        dev_docs = None
        if dev_folder is not None:
            dev_resolved = str(Path(dev_folder).resolve())
            if train_resolved == dev_resolved:
                raise ValueError("Leakage blocked: train_folder and dev_folder resolve to the same directory")
            dev_docs, _ = _load_brat_documents(
                dev_folder,
                labels=self.labels,
                include_discontinuous=include_discontinuous,
            )
        return self.fit_documents(train_docs, dev_documents=dev_docs, source_tag=train_resolved)

    @torch.inference_mode() if torch is not None else (lambda fn: fn)  # type: ignore[misc]
    def _decode_indexed_chunks(
        self,
        n_docs: int,
        indexed_chunks: Sequence[Tuple[int, _EncodedChunk]],
        *,
        sort_by_length: bool = True,
        batch_size: Optional[int] = None,
        fixed_max_subwords: Optional[int] = None,
    ) -> List[Set[Tuple[str, int, int]]]:
        """Decode `(doc_idx, chunk)` items with dynamic batch-max subword padding."""
        assert self.model_ is not None
        self.model_.eval()
        doc_spans: List[Set[Tuple[str, int, int]]] = [set() for _ in range(n_docs)]
        if not indexed_chunks:
            return doc_spans

        if sort_by_length:
            # Canonical subword-length + token-ID ordering guarantees permutation invariance across batch orders
            ordered = sorted(indexed_chunks, key=lambda item: (len(item[1].input_ids), item[1].input_ids))
        else:
            ordered = list(indexed_chunks)

        eff_bs = int(batch_size) if batch_size is not None else self.eval_batch_size
        emit_fn = self._compiled_emissions_fn_ if self._compiled_emissions_fn_ is not None else self.model_.compute_emissions
        use_bf16 = self.device.startswith("cuda") and torch.cuda.is_bf16_supported()
        amp_dtype = torch.bfloat16 if use_bf16 else torch.float32

        for start_i in range(0, len(ordered), eff_bs):
            sub = ordered[start_i : start_i + eff_bs]
            sub_chunks = [ch for _, ch in sub]
            batch = self._collate_chunks(sub_chunks, fixed_max_subwords=fixed_max_subwords)
            with torch.autocast(
                device_type="cuda" if self.device.startswith("cuda") else "cpu",
                dtype=amp_dtype,
                enabled=use_bf16,
            ):
                emissions = emit_fn(
                    batch["input_ids"],
                    batch["attention_mask"],
                    batch["first_piece_positions"],
                    batch["ortho_features"],
                )
            paths, _ = self.model_.crf.viterbi_decode(emissions.float(), mask=batch["word_mask"])
            for (doc_idx, ch), tag_ids in zip(sub, paths):
                doc_spans[doc_idx] |= bioes_ids_to_spans(ch.toks, tag_ids, self.states_)
        return doc_spans

    @torch.inference_mode() if torch is not None else (lambda fn: fn)  # type: ignore[misc]
    def find_spans_batch(
        self,
        texts: Sequence[str],
        *,
        sort_by_length: bool = True,
        batch_size: Optional[int] = None,
    ) -> List[Set[Tuple[str, int, int]]]:
        """Predict exact `(label, start_char, end_char)` spans across a batch of protocol texts."""
        if not self.is_fitted or self.model_ is None:
            raise RuntimeError("TransformerBioesCrfTagger must be fit() before calling find_spans_batch()")
        if not texts:
            return []
        indexed: List[Tuple[int, _EncodedChunk]] = [
            (doc_idx, ch)
            for doc_idx, txt in enumerate(texts)
            for ch in self._chunk_document(txt, gold_spans=None)
        ]
        return self._decode_indexed_chunks(
            len(texts),
            indexed,
            sort_by_length=sort_by_length,
            batch_size=batch_size,
        )

    @torch.inference_mode() if torch is not None else (lambda fn: fn)  # type: ignore[misc]
    def find_spans(self, text: str) -> Set[Tuple[str, int, int]]:
        """Predict exact `(label, start_char, end_char)` spans on free-form protocol text."""
        if not self.is_fitted or self.model_ is None:
            raise RuntimeError("TransformerBioesCrfTagger must be fit() before calling find_spans()")
        chunks = self._chunk_document(text, gold_spans=None)
        if not chunks:
            return set()
        indexed = [(0, ch) for ch in chunks]
        return self._decode_indexed_chunks(1, indexed, sort_by_length=False, batch_size=self.eval_batch_size)[0]

    def benchmark_inference_throughput(self, texts: Sequence[str]) -> Dict[str, Any]:
        """Benchmark single-doc fixed-length padding vs length-sorted dynamic-padded batch inference."""
        if not self.is_fitted or self.model_ is None:
            raise RuntimeError("TransformerBioesCrfTagger must be fit() before benchmarking")
        sample = list(texts)
        if not sample:
            raise ValueError("texts must be non-empty")

        # Warmup
        _ = self.find_spans_batch(sample[: min(4, len(sample))])
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

        # Baseline: per-document fixed max_subwords padding
        t_base0 = time.perf_counter()
        base_preds: List[Set[Tuple[str, int, int]]] = []
        for txt in sample:
            chs = [(0, ch) for ch in self._chunk_document(txt, gold_spans=None)]
            base_preds.append(
                self._decode_indexed_chunks(
                    1,
                    chs,
                    sort_by_length=False,
                    batch_size=self.batch_size,
                    fixed_max_subwords=self.max_subwords,
                )[0]
            )
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        base_s = max(1e-9, time.perf_counter() - t_base0)

        # Squeezed: length-sorted dynamic batch-max subword padding
        t_opt0 = time.perf_counter()
        opt_preds = self.find_spans_batch(sample)
        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        opt_s = max(1e-9, time.perf_counter() - t_opt0)

        exact_doc_agreement = sum(1 for a, b in zip(base_preds, opt_preds) if a == b) / float(len(sample))
        return {
            "n_protocols": len(sample),
            "fixed_pad_single_doc_s": round(base_s, 4),
            "dynamic_pad_batched_s": round(opt_s, 4),
            "fixed_pad_docs_per_s": round(len(sample) / base_s, 2),
            "dynamic_pad_docs_per_s": round(len(sample) / opt_s, 2),
            "speedup_dynamic_vs_fixed_x": round(base_s / opt_s, 2),
            "exact_span_agreement_rate": round(exact_doc_agreement, 6),
        }

    def parse_quantities(self, text: str) -> List[ParsedQuantity]:
        """Predict spans via constrained BIOES Viterbi and normalize into canonical Auto-Lab units."""
        spans = self.find_spans(text)
        ordered = sorted(spans, key=lambda item: (item[1], item[2], item[0]))
        return [_normalize_span(lbl, s, e, text[s:e]) for lbl, s, e in ordered]

    def evaluate_folder(
        self,
        folder: Path | str,
        *,
        include_discontinuous: bool = True,
        forbid_train_overlap: bool = False,
    ) -> Dict[str, Any]:
        """Score tagger on a BRAT folder with split-ID leakage block and SHA-256 duplicate audit."""
        resolved = str(Path(folder).resolve())
        docs, ann_totals = _load_brat_documents(
            folder,
            labels=self.labels,
            include_discontinuous=include_discontinuous,
        )
        id_overlap = sum(1 for doc_id, _, _ in docs if f"{resolved}:{doc_id}" in self.train_doc_ids_)
        if forbid_train_overlap and id_overlap > 0:
            raise ValueError(
                f"Data leakage detected: {id_overlap} protocol file(s) in {folder} "
                "belong to the training split"
            )

        sha_overlap = sum(1 for _, txt, _ in docs if _doc_sha256(txt) in self.train_doc_sha256s_)
        preds = self.find_spans_batch([txt for _, txt, _ in docs])
        all_pairs = []
        unseen_sha_pairs = []
        for pred, (_, txt, gold) in zip(preds, docs):
            all_pairs.append((pred, gold))
            if _doc_sha256(txt) not in self.train_doc_sha256s_:
                unseen_sha_pairs.append((pred, gold))

        metrics, micro = _compute_corpus_metrics(self.labels, all_pairs)
        _, unseen_micro = _compute_corpus_metrics(self.labels, unseen_sha_pairs)
        return {
            "protocols": len(docs),
            "train_overlap_documents": id_overlap,
            "upstream_text_sha256_duplicates": sha_overlap,
            "unseen_text_protocols": len(unseen_sha_pairs),
            "unseen_text_micro_f1_exact": round(float(unseen_micro["F1_exact"]), 4),
            "unseen_text_micro_f1_overlap": round(float(unseen_micro["F1_overlap"]), 4),
            "metrics": metrics,
            "micro": micro,
            **ann_totals,
        }

    def clone_unfit(self, *, seed: Optional[int] = None, **overrides: Any) -> "TransformerBioesCrfTagger":
        """Create an unfit clone with identical architecture/hyperparameters."""
        kw: Dict[str, Any] = dict(
            encoder_name_or_path=self.encoder_name_or_path,
            labels=self.labels,
            encoder_lr=self.encoder_lr,
            head_lr=self.head_lr,
            weight_decay=self.weight_decay,
            epochs=self.epochs,
            batch_size=self.batch_size,
            eval_batch_size=self.eval_batch_size,
            dropout=self.dropout,
            fn_margin=self.fn_margin,
            fp_margin=self.fp_margin,
            aux_ce_weight=self.aux_ce_weight,
            max_words_per_chunk=self.max_words_per_chunk,
            max_subwords=self.max_subwords,
            seed=self.seed if seed is None else int(seed),
            device=self.device,
            local_files_only=self.local_files_only,
            compile_model=self.compile_model,
        )
        kw.update(overrides)
        return TransformerBioesCrfTagger(**kw)
