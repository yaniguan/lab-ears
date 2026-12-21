"""Discourse-aware wet-lab prose-to-ProtocolDAG compiler, LLM adapter, and formal verifier.

Compiles non-standard free-form wet-lab protocol prose into canonical
``autolab-protocol-dag/v1`` directed acyclic execution graphs while enforcing:

1. **BIOES + Quantitative Span Grounding**: Bridges ``protocol.learned_tagger``
   (``LinearChainSpanTagger``, ``tokenize_protocol_lines``) and ``demo.parse_protocol``
   with deterministic wet-lab shorthand canonicalization (``RT`` -> ``25.0 C``,
   ``ice`` / ``on ice`` / ``ice-bath`` -> ``4.0 C``, ``dry ice`` -> ``-78.0 C``,
   ``O/N`` / ``overnight`` -> ``43200.0 s``, ``µL`` / ``mL`` -> integer ``nL`` & ``uL``)
   and strict fail-closed vague-parameter rejection.
2. **Discourse vs. Execution-Order Resolution**: Resolves retroactive temporal clauses
   (``after``, ``once``, ``prior to``, ``before``), implicit vessel/phase coreference,
   ``centrifuge`` ``supernatant`` / ``pellet`` parallel phase splits, ``meanwhile`` /
   ``in parallel`` / ``in a separate tube`` concurrent branches, and ``3x wash`` loop
   unrolling, optionally backed by stdlib HTTPS JSON-schema LLM adapters
   (OpenAI, Gemini, Anthropic, or custom test callables).
3. **Formal ProtocolDAG Verification & CEGAR Self-Repair**: Certifies strict topological
   rank witnesses ``tau(u) < tau(v)``, derived-phase entity provenance continuity,
   Bernstein ``RAW``/``WAR``/``WAW`` vessel hazard completeness and multi-linearization
   confluence, physical parameter bounds, and Bellman-Ford Simple Temporal Network (STN)
   ``[min_lag_s, max_lag_s]`` feasibility, feeding counterexamples back into a bounded
   CEGAR repair loop (``max_repairs=3``).

Usage:
    python -m protocol.dag_compiler --text "Pellet cells at 4000xg for 5 min; transfer the supernatant to Tube B while resuspending the pellet in 200 uL lysis buffer."
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import math
import os
import re
import sys
import urllib.error
import urllib.request
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import (
    Any,
    ClassVar,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.parse_protocol import (
    ParsedQuantity,
    _normalize_span,
)
from demo.parse_protocol import (
    find_spans as find_rule_spans,
)
from protocol.learned_tagger import (
    CORE_LABELS,
    LinearChainSpanTagger,
    _build_bioes_space,
    load_tagger_bundle,
    spans_to_bioes_ids,
    tokenize_protocol_lines,
)


def _resolve_llm_model(model: "str | None") -> str:
    """Return the explicit model name, else ``$LLM_MODEL``; no vendor model is assumed."""
    resolved = model or os.environ.get("LLM_MODEL")
    if not resolved:
        raise ValueError(
            "No LLM model configured: pass model=... or set the LLM_MODEL environment variable."
        )
    return resolved


PROTOCOL_DAG_SCHEMA_VERSION = "autolab-protocol-dag/v1"
ABSOLUTE_ZERO_C = -273.15

ALLOWED_DEPENDENCY_KINDS: frozenset[str] = frozenset(
    {
        "RAW",
        "WAR",
        "WAW",
        "DISCOURSE_BEFORE",
        "DISCOURSE_AFTER",
        "PHASE_SPLIT",
        "TEMPORAL",
    }
)

STRICT_DERIVED_ENTITIES: frozenset[str] = frozenset(
    {
        "supernatant",
        "pellet",
        "filtrate",
        "retentate",
        "eluate",
        "flow-through",
    }
)

ALL_DERIVED_ENTITIES: frozenset[str] = STRICT_DERIVED_ENTITIES | frozenset({"lysate"})

PHASE_PRODUCER_OPS: dict[str, tuple[str, ...]] = {
    "centrifuge": ("supernatant", "pellet"),
    "spin": ("supernatant", "pellet"),
    "pellet": ("supernatant", "pellet"),
    "filter": ("filtrate", "retentate"),
    "elute": ("eluate",),
    "lyse": ("lysate",),
    "sonicate": ("lysate",),
}

SHORTHAND_CANONICAL_TEMPS_C: dict[str, float] = {
    "rt": 25.0,
    "room temperature": 25.0,
    "room temp": 25.0,
    "ambient": 25.0,
    "ambient temperature": 25.0,
    "ice": 4.0,
    "on ice": 4.0,
    "ice-bath": 4.0,
    "ice bath": 4.0,
    "ice-cold": 4.0,
    "ice cold": 4.0,
    "cold": 4.0,
    "dry ice": -78.0,
    "on dry ice": -78.0,
    "liquid nitrogen": -196.0,
    "ln2": -196.0,
}

SHORTHAND_CANONICAL_TIMES_S: dict[str, float] = {
    "o/n": 43200.0,
    "overnight": 43200.0,
    "over night": 43200.0,
}

_BIOES_STATES, _BIOES_S2I, _, _, _ = _build_bioes_space(
    tuple(list(CORE_LABELS) + ["Concentration"])
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ProtocolCompilationError(ValueError):
    """Base fail-closed error raised when prose cannot compile to a verified ProtocolDAG."""


class VagueParameterError(ProtocolCompilationError):
    """Raised when wet-lab prose contains underspecified or vague quantities/durations."""


class EntityProvenanceError(ProtocolCompilationError):
    """Raised when a step consumes an orphan derived entity without a causal producer."""


class ProtocolVerificationError(ProtocolCompilationError):
    """Raised when formal DAG verification fails after bounded CEGAR repair."""

    def __init__(self, message: str, report: VerificationReport | None = None) -> None:
        super().__init__(message)
        self.report = report


# ---------------------------------------------------------------------------
# Canonical autolab-protocol-dag/v1 Data Model
# ---------------------------------------------------------------------------


def _is_finite_num(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _dedupe_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        s = str(item).strip()
        if s and s not in seen:
            seen.add(s)
            out.append(s)
    return out


def _canonical_default_params() -> dict[str, Any]:
    return {
        "volume_nl": None,
        "volume_ul": None,
        "temp_c": None,
        "duration_s": None,
        "speed_rcf": None,
        "speed_rpm": None,
        "concentration": None,
    }


@dataclass
class ProtocolStepNode:
    """Single atomic operation node in an ``autolab-protocol-dag/v1`` execution graph."""

    node_id: str
    op: str
    raw_text: str
    reads_resources: list[str] = field(default_factory=list)
    writes_resources: list[str] = field(default_factory=list)
    produced_entities: list[str] = field(default_factory=list)
    consumed_entities: list[str] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=_canonical_default_params)
    bioes_spans: list[dict[str, Any]] = field(default_factory=list)
    topological_rank: int = 0

    def __post_init__(self) -> None:
        self.node_id = str(self.node_id).strip()
        self.op = str(self.op).strip().lower()
        self.raw_text = str(self.raw_text)
        self.reads_resources = _dedupe_preserve_order(self.reads_resources)
        self.writes_resources = _dedupe_preserve_order(self.writes_resources)
        self.produced_entities = _dedupe_preserve_order(self.produced_entities)
        self.consumed_entities = _dedupe_preserve_order(self.consumed_entities)
        merged_params = _canonical_default_params()
        if self.params:
            merged_params.update(dict(self.params))
        self.params = merged_params
        self.bioes_spans = [dict(sp) for sp in (self.bioes_spans or [])]
        self.topological_rank = int(self.topological_rank)

    def to_dict(self) -> dict[str, Any]:
        return {
            "node_id": self.node_id,
            "op": self.op,
            "raw_text": self.raw_text,
            "reads_resources": list(self.reads_resources),
            "writes_resources": list(self.writes_resources),
            "produced_entities": list(self.produced_entities),
            "consumed_entities": list(self.consumed_entities),
            "params": copy.deepcopy(self.params),
            "bioes_spans": copy.deepcopy(self.bioes_spans),
            "topological_rank": int(self.topological_rank),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtocolStepNode:
        return cls(
            node_id=str(data["node_id"]),
            op=str(data.get("op", "step")),
            raw_text=str(data.get("raw_text", "")),
            reads_resources=list(data.get("reads_resources", [])),
            writes_resources=list(data.get("writes_resources", [])),
            produced_entities=list(data.get("produced_entities", [])),
            consumed_entities=list(data.get("consumed_entities", [])),
            params=dict(data.get("params", {})),
            bioes_spans=list(data.get("bioes_spans", [])),
            topological_rank=int(data.get("topological_rank", 0)),
        )


@dataclass(frozen=True)
class DependencyEdge:
    """Directed causal, discourse, phase-split, or vessel-hazard dependency edge."""

    src: str
    dst: str
    kind: str = "RAW"
    resource: str | None = None
    min_lag_s: float = 0.0
    max_lag_s: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "src": self.src,
            "dst": self.dst,
            "kind": self.kind,
            "resource": self.resource,
            "min_lag_s": float(self.min_lag_s),
            "max_lag_s": float(self.max_lag_s) if self.max_lag_s is not None else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> DependencyEdge:
        max_lag = data.get("max_lag_s")
        return cls(
            src=str(data["src"]),
            dst=str(data["dst"]),
            kind=str(data.get("kind", "RAW")),
            resource=str(data["resource"]) if data.get("resource") is not None else None,
            min_lag_s=float(data.get("min_lag_s", 0.0) or 0.0),
            max_lag_s=float(max_lag) if max_lag is not None else None,
        )


def _compute_dag_topology_and_metrics(
    nodes: Sequence[ProtocolStepNode],
    edges: Sequence[DependencyEdge],
) -> tuple[bool, list[str], dict[str, int], list[list[str]], float]:
    """Compute deterministic Kahn topological order, depth layers, and critical path."""
    node_ids = [n.node_id for n in nodes]
    node_pos = {nid: idx for idx, nid in enumerate(node_ids)}
    node_map = {n.node_id: n for n in nodes}

    adj: dict[str, list[DependencyEdge]] = {nid: [] for nid in node_ids}
    in_deg: dict[str, int] = {nid: 0 for nid in node_ids}
    seen_pairs: set[tuple[str, str, str, str | None]] = set()

    has_invalid_endpoint_or_self_loop = False
    for e in edges:
        if e.src not in node_pos or e.dst not in node_pos or e.src == e.dst:
            has_invalid_endpoint_or_self_loop = True
            continue
        sig = (e.src, e.dst, e.kind, e.resource)
        if sig in seen_pairs:
            continue
        seen_pairs.add(sig)
        adj[e.src].append(e)
        in_deg[e.dst] += 1

    ready = sorted([nid for nid in node_ids if in_deg[nid] == 0], key=lambda x: node_pos[x])
    topo_order: list[str] = []
    in_deg_work = dict(in_deg)

    while ready:
        cur = ready.pop(0)
        topo_order.append(cur)
        newly_ready: list[str] = []
        for edge in adj[cur]:
            in_deg_work[edge.dst] -= 1
            if in_deg_work[edge.dst] == 0:
                newly_ready.append(edge.dst)
        if newly_ready:
            ready.extend(newly_ready)
            ready.sort(key=lambda x: node_pos[x])

    is_acyclic = (len(topo_order) == len(node_ids)) and not has_invalid_endpoint_or_self_loop
    if not is_acyclic:
        remaining = [nid for nid in node_ids if nid not in set(topo_order)]
        full_order = topo_order + remaining
        ranks = {nid: idx for idx, nid in enumerate(full_order)}
        return False, full_order, ranks, [full_order] if full_order else [], 0.0

    ranks = {nid: idx for idx, nid in enumerate(topo_order)}
    depth: dict[str, int] = {nid: 0 for nid in node_ids}
    earliest_start: dict[str, float] = {nid: 0.0 for nid in node_ids}

    for u in topo_order:
        raw_dur_u = node_map[u].params.get("duration_s")
        dur_u = max(0.0, float(raw_dur_u)) if _is_finite_num(raw_dur_u) else 0.0
        for edge in adj[u]:
            v = edge.dst
            depth[v] = max(depth[v], depth[u] + 1)
            lag = max(0.0, float(edge.min_lag_s)) if _is_finite_num(edge.min_lag_s) else 0.0
            cand_start = earliest_start[u] + dur_u + lag
            earliest_start[v] = max(earliest_start[v], cand_start)

    max_depth = max(depth.values(), default=-1)
    layers: list[list[str]] = [[] for _ in range(max_depth + 1)]
    for nid in topo_order:
        layers[depth[nid]].append(nid)

    critical_path_s = 0.0
    for nid in topo_order:
        raw_dur_n = node_map[nid].params.get("duration_s")
        dur_n = max(0.0, float(raw_dur_n)) if _is_finite_num(raw_dur_n) else 0.0
        ef = earliest_start[nid] + dur_n
        critical_path_s = max(critical_path_s, ef)

    return True, topo_order, ranks, layers, round(critical_path_s, 6)


@dataclass
class ProtocolDAG:
    """Canonical ``autolab-protocol-dag/v1`` directed acyclic protocol graph."""

    protocol_id: str
    nodes: list[ProtocolStepNode]
    edges: list[DependencyEdge]
    schema_version: str = PROTOCOL_DAG_SCHEMA_VERSION
    reads_resources: list[str] = field(default_factory=list)
    writes_resources: list[str] = field(default_factory=list)
    topological_order: list[str] = field(default_factory=list)
    topological_rank: dict[str, int] = field(default_factory=dict)
    depth_layers: list[list[str]] = field(default_factory=list)
    critical_path_s: float = 0.0
    dag_sha256: str = ""
    preserve_explicit_ranks: bool = field(default=False, repr=False)

    def __post_init__(self) -> None:
        self.protocol_id = str(self.protocol_id).strip() or "protocol_001"
        self.nodes = list(self.nodes)
        self.edges = list(self.edges)

        if not self.reads_resources:
            self.reads_resources = sorted(
                {r for n in self.nodes for r in n.reads_resources}
            )
        else:
            self.reads_resources = sorted(_dedupe_preserve_order(self.reads_resources))

        if not self.writes_resources:
            self.writes_resources = sorted(
                {r for n in self.nodes for r in n.writes_resources}
            )
        else:
            self.writes_resources = sorted(_dedupe_preserve_order(self.writes_resources))

        is_acyclic, topo_order, computed_ranks, layers, crit_s = (
            _compute_dag_topology_and_metrics(self.nodes, self.edges)
        )
        if not self.topological_order:
            self.topological_order = topo_order
        if not self.depth_layers:
            self.depth_layers = layers
        if self.critical_path_s == 0.0 and crit_s > 0.0:
            self.critical_path_s = crit_s

        if self.preserve_explicit_ranks and self.topological_rank:
            self.topological_rank = {str(k): int(v) for k, v in self.topological_rank.items()}
            for n in self.nodes:
                if n.node_id in self.topological_rank:
                    n.topological_rank = self.topological_rank[n.node_id]
        elif is_acyclic and not self.preserve_explicit_ranks:
            self.topological_rank = computed_ranks
            for n in self.nodes:
                n.topological_rank = computed_ranks[n.node_id]
        elif not self.topological_rank:
            self.topological_rank = {n.node_id: int(n.topological_rank) for n in self.nodes}

        self.dag_sha256 = self._compute_sha256()

    def _canonical_payload_without_hash(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "reads_resources": list(self.reads_resources),
            "writes_resources": list(self.writes_resources),
            "topological_order": list(self.topological_order),
            "topological_rank": dict(self.topological_rank),
            "depth_layers": [list(layer) for layer in self.depth_layers],
            "critical_path_s": float(self.critical_path_s),
        }

    def _compute_sha256(self) -> str:
        raw = json.dumps(
            self._canonical_payload_without_hash(),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        payload = self._canonical_payload_without_hash()
        payload["dag_sha256"] = self.dag_sha256
        return payload

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, sort_keys=False)

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        preserve_explicit_ranks: bool = False,
    ) -> ProtocolDAG:
        nodes = [ProtocolStepNode.from_dict(n) for n in data.get("nodes", [])]
        edges = [DependencyEdge.from_dict(e) for e in data.get("edges", [])]
        raw_ranks = data.get("topological_rank")
        rank_dict = (
            {str(k): int(v) for k, v in raw_ranks.items()}
            if isinstance(raw_ranks, Mapping)
            else {}
        )
        return cls(
            schema_version=str(data.get("schema_version", PROTOCOL_DAG_SCHEMA_VERSION)),
            protocol_id=str(data.get("protocol_id", "protocol_001")),
            nodes=nodes,
            edges=edges,
            reads_resources=list(data.get("reads_resources", [])),
            writes_resources=list(data.get("writes_resources", [])),
            topological_order=list(data.get("topological_order", [])),
            topological_rank=rank_dict,
            depth_layers=[list(layer) for layer in data.get("depth_layers", [])],
            critical_path_s=float(data.get("critical_path_s", 0.0) or 0.0),
            preserve_explicit_ranks=preserve_explicit_ranks,
        )

    @classmethod
    def from_json(
        cls,
        text: str,
        *,
        preserve_explicit_ranks: bool = False,
    ) -> ProtocolDAG:
        return cls.from_dict(
            json.loads(text),
            preserve_explicit_ranks=preserve_explicit_ranks,
        )

    def to_mermaid(self, *, direction: str = "TD") -> str:
        """Export the ProtocolDAG as a Mermaid ``flowchart TD`` diagram."""
        dir_tok = direction if direction in ("TD", "LR", "TB", "BT", "RL") else "TD"
        lines: list[str] = [f"flowchart {dir_tok}"]
        for n in self.nodes:
            summary_bits: list[str] = []
            if n.params.get("volume_ul") is not None:
                summary_bits.append(f"{n.params['volume_ul']:g} uL")
            if n.params.get("temp_c") is not None:
                summary_bits.append(f"{n.params['temp_c']:g} C")
            if n.params.get("duration_s") is not None:
                summary_bits.append(f"{n.params['duration_s']:g} s")
            if n.params.get("speed_rcf") is not None:
                summary_bits.append(f"{n.params['speed_rcf']:g} xg")
            elif n.params.get("speed_rpm") is not None:
                summary_bits.append(f"{n.params['speed_rpm']:g} rpm")
            detail = f" ({', '.join(summary_bits)})" if summary_bits else ""
            safe_id = re.sub(r"[^A-Za-z0-9_]", "_", n.node_id)
            label = f"{n.node_id}: {n.op}{detail}".replace('"', "'")
            lines.append(f'    {safe_id}["{label}"]')
        for e in self.edges:
            src_id = re.sub(r"[^A-Za-z0-9_]", "_", e.src)
            dst_id = re.sub(r"[^A-Za-z0-9_]", "_", e.dst)
            edge_lbl = f"{e.kind}: {e.resource}" if e.resource else e.kind
            edge_lbl = edge_lbl.replace('"', "'")
            lines.append(f'    {src_id} -->|"{edge_lbl}"| {dst_id}')
        return "\n".join(lines) + "\n"

    def to_graphviz_dot(self, *, graph_name: str | None = None) -> str:
        """Export the ProtocolDAG in Graphviz DOT format."""
        gname = re.sub(r"[^A-Za-z0-9_]", "_", graph_name or self.protocol_id or "protocol_dag")
        lines: list[str] = [
            f"digraph {gname} {{",
            "    rankdir=TB;",
            '    node [shape=box, style="rounded"];',
        ]
        for n in self.nodes:
            vessels = ",".join(sorted(set(n.reads_resources) | set(n.writes_resources)))
            lbl = f"{n.node_id}: {n.op}"
            if vessels:
                lbl += f" [{vessels}]"
            esc_lbl = lbl.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'    "{n.node_id}" [label="{esc_lbl}"];')
        for e in self.edges:
            elbl = f"{e.kind}:{e.resource}" if e.resource else e.kind
            esc_elbl = elbl.replace("\\", "\\\\").replace('"', '\\"')
            lines.append(f'    "{e.src}" -> "{e.dst}" [label="{esc_elbl}"];')
        lines.append("}")
        return "\n".join(lines) + "\n"

    def to_dot(self, *, graph_name: str | None = None) -> str:
        """Alias for :meth:`to_graphviz_dot`."""
        return self.to_graphviz_dot(graph_name=graph_name)

    def transitive_reduction(self, *, preserve_temporal_bounds: bool = True) -> ProtocolDAG:
        """Return a transitively reduced copy preserving reachability and timing constraints."""
        kind_priority = {
            "PHASE_SPLIT": 0,
            "DISCOURSE_BEFORE": 1,
            "DISCOURSE_AFTER": 2,
            "RAW": 3,
            "WAW": 4,
            "WAR": 5,
            "TEMPORAL": 6,
        }
        grouped: dict[tuple[str, str], list[DependencyEdge]] = defaultdict(list)
        for e in self.edges:
            grouped[(e.src, e.dst)].append(e)

        deduped_edges: list[DependencyEdge] = []
        for group in grouped.values():
            chosen = min(
                group,
                key=lambda item: (
                    0 if item.max_lag_s is not None else 1,
                    -float(item.min_lag_s),
                    kind_priority.get(item.kind, 99),
                ),
            )
            deduped_edges.append(chosen)

        adj: dict[str, set[str]] = defaultdict(set)
        for e in deduped_edges:
            adj[e.src].add(e.dst)

        def _has_indirect_path(u: str, target: str) -> bool:
            queue: deque[str] = deque(nxt for nxt in adj[u] if nxt != target)
            visited: set[str] = set(queue)
            while queue:
                cur = queue.popleft()
                if cur == target:
                    return True
                for nxt in adj.get(cur, ()):
                    if nxt not in visited:
                        visited.add(nxt)
                        queue.append(nxt)
            return False

        reduced_edges: list[DependencyEdge] = []
        for e in deduped_edges:
            if preserve_temporal_bounds and (e.max_lag_s is not None or e.min_lag_s > 0.0):
                reduced_edges.append(e)
                continue
            if _has_indirect_path(e.src, e.dst):
                continue
            reduced_edges.append(e)

        return ProtocolDAG(
            schema_version=self.schema_version,
            protocol_id=self.protocol_id,
            nodes=[ProtocolStepNode.from_dict(n.to_dict()) for n in self.nodes],
            edges=reduced_edges,
        )


# ---------------------------------------------------------------------------
# Deterministic Wet-Lab Discourse & Verification Rules
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RuleViolation:
    """Structured violation emitted by deterministic rules or formal DAG invariants."""

    code: str
    rule: str
    message: str
    node_id: str | None = None
    edge: tuple[str, str] | None = None

    def to_counterexample(self) -> str:
        loc = ""
        if self.node_id:
            loc = f" [node={self.node_id}]"
        elif self.edge:
            loc = f" [edge={self.edge[0]}->{self.edge[1]}]"
        return f"{self.code} ({self.rule}){loc}: {self.message}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "rule": self.rule,
            "message": self.message,
            "node_id": self.node_id,
            "edge": list(self.edge) if self.edge is not None else None,
        }


@dataclass(frozen=True)
class DiscourseOrderConstraint:
    """Constraint asserting that ``antecedent_text`` must execute before ``consequent_text``."""

    antecedent_key: str
    consequent_key: str
    edge_kind: str
    connective: str
    raw_sentence: str


_RT_SHORTHAND_RE = re.compile(
    r"(?<![-\w])RT\b(?!\s*(?:[-/]\s*(?i:PCR|qPCR|LAMP)|"
    r"(?i:reaction|buffer|enzyme|mix|master\s*mix|primer|step|kit|product|"
    r"superscript|polymerase|transcriptase)\b))"
    r"|(?i:\broom\s+temp(?:erature)?\b|\bambient(?:\s+temperature)?\b)"
)
_DRY_ICE_RE = re.compile(r"(?i:\bon\s+dry\s+ice\b|\bdry\s+ice\b)")
_ICE_SHORTHAND_RE = re.compile(
    r"(?i:\bon\s+ice\b|\bice[- ]bath\b|\bice[- ]cold\b|\bcold\s+(?:pbs|tbs|buffer|ethanol|water|media|medium|acetone)\b|\b(?<!dry\s)ice\b)"
)
_LN2_RE = re.compile(r"(?i:\bliquid\s+nitrogen\b|\bLN2\b)")
_OVERNIGHT_RE = re.compile(r"(?:(?<![\w/])(?i:O/N)(?![\w/])|(?i:\bover\s*night\b))")


class ShorthandCanonicalizationRule:
    """Canonicalizes and audits wet-lab temperature, duration, and nanoliter shorthands."""

    name = "ShorthandCanonicalizationRule"

    @staticmethod
    def extract_bioes_and_quantities(
        text: str,
        *,
        tagger: LinearChainSpanTagger | None = None,
    ) -> tuple[list[ParsedQuantity], list[dict[str, Any]]]:
        """Extract merged learned-BIOES + rule/shorthand spans and project onto BIOES token tags."""
        rule_spans = set(find_rule_spans(text, include_concentration=True))
        learned_spans: set[tuple[str, int, int]] = set()
        if tagger is not None and tagger.is_fitted:
            learned_spans = set(tagger.find_spans(text))

        # Add deterministic shorthand spans not covered by WLP BRAT rules (e.g. "O/N", "ice-bath")
        extra_spans: set[tuple[str, int, int]] = set()
        for m in _OVERNIGHT_RE.finditer(text):
            extra_spans.add(("Time", m.start(), m.end()))
        for m in _DRY_ICE_RE.finditer(text):
            extra_spans.add(("Temperature", m.start(), m.end()))
        for m in _ICE_SHORTHAND_RE.finditer(text):
            if not any(s <= m.start() and m.end() <= e for _, s, e in extra_spans):
                extra_spans.add(("Temperature", m.start(), m.end()))
        for m in _RT_SHORTHAND_RE.finditer(text):
            extra_spans.add(("Temperature", m.start(), m.end()))
        for m in _LN2_RE.finditer(text):
            extra_spans.add(("Temperature", m.start(), m.end()))

        # Merge learned + rule + shorthand spans, preferring wider non-overlapping coverage
        merged_raw = sorted(
            learned_spans | rule_spans | extra_spans,
            key=lambda x: (x[1], -(x[2] - x[1]), x[0]),
        )
        deduped: list[tuple[str, int, int]] = []
        for lbl, s, e in merged_raw:
            if any(
                lbl == l2 and s2 <= s and e <= e2
                for l2, s2, e2 in deduped
            ):
                continue
            deduped.append((lbl, s, e))
        deduped.sort(key=lambda x: (x[1], x[2], x[0]))

        quantities: list[ParsedQuantity] = []
        for lbl, s, e in deduped:
            raw_seg = text[s:e]
            q = ShorthandCanonicalizationRule.normalize_quantity_span(lbl, s, e, raw_seg)
            quantities.append(q)

        # Build token-level BIOES tags across tokenized lines
        token_bioes_by_span: list[dict[str, Any]] = []
        line_tok_seqs = tokenize_protocol_lines(text)
        flat_tok_tags: list[tuple[str, int, int, str]] = []
        for toks in line_tok_seqs:
            tag_ids = spans_to_bioes_ids(toks, deduped, _BIOES_S2I)
            for (tok_str, ts, te), tid in zip(toks, tag_ids):
                flat_tok_tags.append((tok_str, ts, te, _BIOES_STATES[tid]))

        for q in quantities:
            overlapping_toks = [
                {"token": tok_str, "start": ts, "end": te, "bioes": btag}
                for tok_str, ts, te, btag in flat_tok_tags
                if ts < q.end and te > q.start
            ]
            token_bioes_by_span.append(
                {
                    "label": q.label,
                    "start": q.start,
                    "end": q.end,
                    "raw": q.raw,
                    "unit": q.unit,
                    "canonical_value": q.canonical_value,
                    "canonical_unit": q.canonical_unit,
                    "tokens": overlapping_toks,
                }
            )

        return quantities, token_bioes_by_span

    @staticmethod
    def normalize_quantity_span(label: str, start: int, end: int, raw: str) -> ParsedQuantity:
        low = re.sub(r"\s+", " ", raw.strip().lower())
        if label == "Temperature":
            if _DRY_ICE_RE.fullmatch(raw.strip()) or "dry ice" in low:
                return ParsedQuantity(
                    label, start, end, raw, -78.0, -78.0, raw.strip(), -78.0, "C", -78.0, -78.0
                )
            if _LN2_RE.fullmatch(raw.strip()) or low in ("ln2", "liquid nitrogen"):
                return ParsedQuantity(
                    label, start, end, raw, -196.0, -196.0, raw.strip(), -196.0, "C", -196.0, -196.0
                )
            if low in SHORTHAND_CANONICAL_TEMPS_C:
                val = SHORTHAND_CANONICAL_TEMPS_C[low]
                return ParsedQuantity(
                    label, start, end, raw, val, val, raw.strip(), val, "C", val, val
                )
            if low.startswith("cold ") or "ice" in low:
                return ParsedQuantity(
                    label, start, end, raw, 4.0, 4.0, raw.strip(), 4.0, "C", 4.0, 4.0
                )
            if low == "rt" or low.startswith(("room temp", "ambient")):
                return ParsedQuantity(
                    label, start, end, raw, 25.0, 25.0, raw.strip(), 25.0, "C", 25.0, 25.0
                )
        if label == "Time" and (
            low in SHORTHAND_CANONICAL_TIMES_S or _OVERNIGHT_RE.fullmatch(raw.strip())
        ):
            return ParsedQuantity(
                label, start, end, raw, 12.0, 12.0, raw.strip(), 43200.0, "s", 43200.0, 43200.0
            )
        return _normalize_span(label, start, end, raw)

    @classmethod
    def canonicalize_params_from_text(
        cls,
        raw_text: str,
        existing_params: Mapping[str, Any] | None = None,
        *,
        tagger: LinearChainSpanTagger | None = None,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        params = _canonical_default_params()
        if existing_params:
            params.update(dict(existing_params))

        quantities, bioes_spans = cls.extract_bioes_and_quantities(raw_text, tagger=tagger)
        shorthands_applied: list[str] = list(params.get("shorthands_applied", []))

        for q in quantities:
            if q.canonical_value is None:
                continue
            if q.label == "Amount" and q.canonical_unit == "uL":
                if params.get("volume_ul") is None:
                    vol_ul = round(float(q.canonical_value), 6)
                    params["volume_ul"] = vol_ul
                    params["volume_nl"] = round(vol_ul * 1000.0)
            elif q.label == "Amount" and q.canonical_unit == "mg":
                if params.get("mass_mg") is None:
                    params["mass_mg"] = round(float(q.canonical_value), 6)
            elif q.label == "Temperature" and q.canonical_unit == "C":
                if params.get("temp_c") is None:
                    params["temp_c"] = round(float(q.canonical_value), 6)
                    low_raw = q.raw.strip().lower()
                    if not any(ch.isdigit() for ch in low_raw) or low_raw == "ln2":
                        shorthands_applied.append(q.raw.strip())
            elif q.label == "Time" and q.canonical_unit == "s":
                if params.get("duration_s") is None:
                    params["duration_s"] = round(float(q.canonical_value), 6)
                    low_raw = q.raw.strip().lower()
                    if not any(ch.isdigit() for ch in low_raw):
                        shorthands_applied.append(q.raw.strip())
            elif q.label == "Speed":
                if q.canonical_unit == "xg" and params.get("speed_rcf") is None:
                    params["speed_rcf"] = round(float(q.canonical_value), 6)
                elif q.canonical_unit == "rpm" and params.get("speed_rpm") is None:
                    params["speed_rpm"] = round(float(q.canonical_value), 6)
            elif q.label == "Concentration" and params.get("concentration") is None:
                params["concentration"] = {
                    "value": round(float(q.canonical_value), 6),
                    "unit": q.canonical_unit,
                    "raw": q.raw,
                }

        # Synchronize volume_ul <-> volume_nl if only one was supplied
        if (
            params.get("volume_ul") is not None
            and params.get("volume_nl") is None
            and _is_finite_num(params["volume_ul"])
        ):
            params["volume_nl"] = round(float(params["volume_ul"]) * 1000.0)
        elif (
            params.get("volume_nl") is not None
            and params.get("volume_ul") is None
            and isinstance(params["volume_nl"], int)
            and not isinstance(params["volume_nl"], bool)
        ):
            params["volume_ul"] = round(float(params["volume_nl"]) / 1000.0, 6)

        # Canonicalize string shorthands accidentally left inside params fields
        raw_temp = params.get("temp_c")
        if isinstance(raw_temp, str):
            low_t = re.sub(r"\s+", " ", raw_temp.strip().lower())
            if low_t in SHORTHAND_CANONICAL_TEMPS_C:
                params["temp_c"] = SHORTHAND_CANONICAL_TEMPS_C[low_t]
                shorthands_applied.append(raw_temp)

        raw_dur = params.get("duration_s")
        if isinstance(raw_dur, str):
            low_d = re.sub(r"\s+", " ", raw_dur.strip().lower())
            if low_d in SHORTHAND_CANONICAL_TIMES_S:
                params["duration_s"] = SHORTHAND_CANONICAL_TIMES_S[low_d]
                shorthands_applied.append(raw_dur)

        if shorthands_applied:
            params["shorthands_applied"] = _dedupe_preserve_order(shorthands_applied)
        return params, bioes_spans

    def check(self, dag: ProtocolDAG) -> list[RuleViolation]:
        violations: list[RuleViolation] = []
        for node in dag.nodes:
            p = node.params
            if isinstance(p.get("temp_c"), str) or isinstance(p.get("duration_s"), str):
                violations.append(
                    RuleViolation(
                        code="SHORTHAND_NOT_CANONICALIZED",
                        rule=self.name,
                        node_id=node.node_id,
                        message=(
                            f"Node '{node.node_id}' retains uncanonicalized string shorthand in "
                            f"params (temp_c={p.get('temp_c')!r}, duration_s={p.get('duration_s')!r})."
                        ),
                    )
                )
                continue

            vol_ul = p.get("volume_ul")
            vol_nl = p.get("volume_nl")
            if vol_ul is not None:
                if vol_nl is None or not isinstance(vol_nl, int) or isinstance(vol_nl, bool):
                    violations.append(
                        RuleViolation(
                            code="SHORTHAND_NOT_CANONICALIZED",
                            rule=self.name,
                            node_id=node.node_id,
                            message=(
                                f"Node '{node.node_id}' specifies volume_ul={vol_ul!r} without "
                                f"integer nanoliter volume_nl (got {vol_nl!r})."
                            ),
                        )
                    )
                elif _is_finite_num(vol_ul):
                    expected_nl = round(float(vol_ul) * 1000.0)
                    if abs(vol_nl - expected_nl) > 1:
                        violations.append(
                            RuleViolation(
                                code="SHORTHAND_NOT_CANONICALIZED",
                                rule=self.name,
                                node_id=node.node_id,
                                message=(
                                    f"Node '{node.node_id}' has inconsistent volume_nl={vol_nl} vs "
                                    f"volume_ul={vol_ul} (expected {expected_nl} nL)."
                                ),
                            )
                        )

            # Check raw_text shorthands were reflected into canonical params
            if _OVERNIGHT_RE.search(node.raw_text) and p.get("duration_s") is None:
                violations.append(
                    RuleViolation(
                        code="SHORTHAND_NOT_CANONICALIZED",
                        rule=self.name,
                        node_id=node.node_id,
                        message=f"Node '{node.node_id}' mentions overnight/O/N without canonical duration_s=43200.0.",
                    )
                )
            if (
                _DRY_ICE_RE.search(node.raw_text)
                or _ICE_SHORTHAND_RE.search(node.raw_text)
                or _RT_SHORTHAND_RE.search(node.raw_text)
            ) and p.get("temp_c") is None:
                violations.append(
                    RuleViolation(
                        code="SHORTHAND_NOT_CANONICALIZED",
                        rule=self.name,
                        node_id=node.node_id,
                        message=f"Node '{node.node_id}' mentions thermal shorthand in raw_text without canonical temp_c.",
                    )
                )
        return violations


_VAGUE_QUANTITY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "vague_amount_quantifier",
        re.compile(
            r"\b(?:"
            r"a\s+(?:splash|dash|pinch|drop|smidge|tad|bit|little|handful|sprinkle|scoop|dab)\s+of|"
            r"a\s+(?:splash|dash|pinch|scoop|dab)\b|"
            r"a\s+spatula\s+tip(?:\s+of)?|"
            r"(?:a\s+few|several|some)\s+drops?\b|"
            r"a\s+(?:small|tiny|minimal|trace|liberal|generous|moderate|suitable|appropriate)\s+(?:amount|volume|quantity)\b|"
            r"(?:enough|sufficient)\s+to\s+(?:cover|submerge|wet)\b|"
            r"\b(?:to\s+taste|as\s+(?:needed|required)|q\.?s\.?|unmeasured)\b|"
            r"(?:add|dispense|pipette|transfer|aliquot|mix(?:\s+in)?|resuspend\s+in|dilute\s+with)\s+"
            r"(?:some|a\s+little|a\s+bit(?:\s+of)?|enough|sufficient|plenty\s+of)\b|"
            r"\bsome\s+(?:buffer|ethanol|water|pbs|tbs|media|medium|lysis\s+buffer|elution\s+buffer|"
            r"wash\s+buffer|reagent|solvent|enzyme|solution|acid|base)\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        "vague_duration_modifier",
        re.compile(
            r"\b(?:"
            r"briefly|momentarily|"
            r"for\s+a\s+(?:while|moment|bit|short\s+time|little\s+while|few\s+moments?|"
            r"few\s+seconds?|few\s+minutes?|couple\s+(?:of\s+)?minutes?|couple\s+(?:of\s+)?seconds?)|"
            r"for\s+several\s+(?:seconds?|minutes?|hours?)|"
            r"wait\s+a\s+(?:moment|bit|while)"
            r")\b",
            re.IGNORECASE,
        ),
    ),
    (
        "vague_speed_or_thermal_modifier",
        re.compile(
            r"\b(?:"
            r"(?:spin|centrifuge|microfuge|vortex)\s+(?:gently|lightly|hard|fast|slowly)\b|"
            r"at\s+(?:low|medium|moderate)\s+speed\b|"
            r"(?:warm|heat|cool|chill)\s+slightly\b|"
            r"at\s+(?:lukewarm|tepid)\s+temperature\b"
            r")",
            re.IGNORECASE,
        ),
    ),
)

_WHOLE_ENTITY_OR_VESSEL_TRANSFER_RE = re.compile(
    r"\b(?:the\s+(?:supernatant|pellet|filtrate|retentate|eluate|flow[- ]through|lysate|"
    r"separate\s+tube|reaction|mixture|contents?)|"
    r"both\s+(?:tubes?|fractions?|phases?|samples?)|all\s+(?:tubes?|samples?))\b"
    r"|^\s*(?:add|transfer|combine|pool|dispense)\s+(?:the\s+contents\s+of\s+)?"
    r"(?:Tube|Plate|Well|Column|Flask|Vial|Sample)\s+(?:[A-Z]\d{0,2}|\d{1,3})\b",
    re.IGNORECASE,
)


class VagueParameterRejectionRule:
    """Fails closed on ambiguous or underspecified wet-lab quantities, times, or speeds."""

    name = "VagueParameterRejectionRule"

    def scan_text(self, text: str, *, node_id: str | None = None) -> list[RuleViolation]:
        violations: list[RuleViolation] = []
        for reason_tag, pat in _VAGUE_QUANTITY_PATTERNS:
            for m in pat.finditer(text):
                violations.append(
                    RuleViolation(
                        code="VAGUE_PARAMETER",
                        rule=self.name,
                        node_id=node_id,
                        message=(
                            f"Ambiguous unspecified parameter phrase {m.group(0)!r} ({reason_tag}); "
                            "refusing to hallucinate numeric wet-lab setpoints."
                        ),
                    )
                )
        return violations

    def check(self, dag: ProtocolDAG, *, raw_prose: str | None = None) -> list[RuleViolation]:
        violations: list[RuleViolation] = []
        if raw_prose:
            violations.extend(self.scan_text(raw_prose))

        for node in dag.nodes:
            node_vague = self.scan_text(node.raw_text, node_id=node.node_id)
            violations.extend(node_vague)

            # Anti-hallucination guard: if raw_text was vague OR has zero quantitative spans,
            # reject ungrounded numeric volumes/durations injected by an LLM.
            quantities, _ = ShorthandCanonicalizationRule.extract_bioes_and_quantities(node.raw_text)
            has_amount_span = any(q.label in ("Amount", "Concentration") for q in quantities)
            has_time_span = any(q.label == "Time" for q in quantities)

            if node_vague and (
                node.params.get("volume_ul") is not None or node.params.get("duration_s") is not None
            ):
                violations.append(
                    RuleViolation(
                        code="UNGROUNDED_HALLUCINATED_NUMBER",
                        rule=self.name,
                        node_id=node.node_id,
                        message=(
                            f"Node '{node.node_id}' contains vague text {node.raw_text!r} yet "
                            "populated numeric setpoints without textual grounding."
                        ),
                    )
                )
            elif node.raw_text.strip() and not has_amount_span and node.params.get("volume_ul") is not None:
                if not node.params.get("allow_inferred_volume", False):
                    violations.append(
                        RuleViolation(
                            code="UNGROUNDED_HALLUCINATED_NUMBER",
                            rule=self.name,
                            node_id=node.node_id,
                            message=(
                                f"Node '{node.node_id}' sets volume_ul={node.params['volume_ul']} "
                                f"with no quantitative Amount span in {node.raw_text!r}."
                            ),
                        )
                    )
            elif (
                node.raw_text.strip()
                and not has_time_span
                and node.params.get("duration_s") is not None
                and not node.params.get("allow_inferred_duration", False)
            ):
                violations.append(
                    RuleViolation(
                        code="UNGROUNDED_HALLUCINATED_NUMBER",
                        rule=self.name,
                        node_id=node.node_id,
                        message=(
                            f"Node '{node.node_id}' sets duration_s={node.params['duration_s']} "
                            f"with no quantitative Time span in {node.raw_text!r}."
                        ),
                    )
                )

            # Bare reagent addition with neither concrete amount/concentration nor whole-phase/vessel transfer
            if (
                node.op in ("add", "dispense", "pipette")
                and node.params.get("volume_ul") is None
                and node.params.get("mass_mg") is None
                and node.params.get("concentration") is None
                and not has_amount_span
                and not _WHOLE_ENTITY_OR_VESSEL_TRANSFER_RE.search(node.raw_text)
            ):
                violations.append(
                    RuleViolation(
                        code="VAGUE_PARAMETER",
                        rule=self.name,
                        node_id=node.node_id,
                        message=(
                            f"Liquid/reagent addition node '{node.node_id}' ({node.raw_text!r}) "
                            "omits concrete volume, mass, or concentration."
                        ),
                    )
                )

        return violations


_ACTION_VERB_STEM_RE = re.compile(
    r"\b(?:"
    r"add(?:s|ed|ing)?|dispens(?:e|es|ed|ing)|pipett(?:e|es|ed|ing)|"
    r"aspirat(?:e|es|ed|ing)|transfer(?:s|red|ring)?|aliquot(?:s|ed|ing)?|"
    r"incubat(?:e|es|ed|ing)|heat(?:s|ed|ing)?|pre-?heat(?:s|ed|ing)?|"
    r"warm(?:s|ed|ing)?|cool(?:s|ed|ing)?|chill(?:s|ed|ing)?|thaw(?:s|ed|ing)?|"
    r"centrifug(?:e|es|ed|ing)|spin(?:s|ning)?|spun|pellet(?:s|ed|ing)?|microfug(?:e|es|ed|ing)|"
    r"vortex(?:es|ed|ing)?|mix(?:es|ed|ing)?|resuspend(?:s|ed|ing)?|suspend(?:s|ed|ing)?|"
    r"wash(?:es|ed|ing)?|rins(?:e|es|ed|ing)|elut(?:e|es|ed|ing)|"
    r"filter(?:s|ed|ing)?|lys(?:e|es|ed|ing)|sonicat(?:e|es|ed|ing)|"
    r"discard(?:s|ed|ing)?|decant(?:s|ed|ing)?|combin(?:e|es|ed|ing)|pool(?:s|ed|ing)?|"
    r"invert(?:s|ed|ing)?|shake(?:s|n)?|shaking|stir(?:s|red|ring)?|boil(?:s|ed|ing)?"
    r")\b",
    re.IGNORECASE,
)

_FRONTED_BEFORE_RE = re.compile(
    r"^\s*(?P<conn>prior\s+to|before|ahead\s+of)\s+(?P<sub>.+?),\s*(?P<main>.+?)\s*$",
    re.IGNORECASE,
)
_FRONTED_AFTER_RE = re.compile(
    r"^\s*(?P<conn>after|once|following|upon|as\s+soon\s+as)\s+(?P<sub>.+?),\s*(?P<main>.+?)\s*$",
    re.IGNORECASE,
)
_MID_AFTER_RE = re.compile(
    r"^(?P<main>.+?)\s+\b(?P<conn>only\s+after|after|once|as\s+soon\s+as|following)\s+(?P<sub>.+?)\s*$",
    re.IGNORECASE,
)
_MID_BEFORE_RE = re.compile(
    r"^(?P<main>.+?)\s+\b(?P<conn>prior\s+to|before)\s+(?P<sub>.+?)\s*$",
    re.IGNORECASE,
)


def _clause_fingerprint(text: str) -> str:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    stop = {"the", "a", "an", "to", "into", "in", "on", "at", "for", "of", "with", "been", "has", "have", "was", "is"}
    kept = [t for t in toks if t not in stop]
    return " ".join(kept[:8])


def _match_node_for_clause_key(nodes: Sequence[ProtocolStepNode], key: str) -> ProtocolStepNode | None:
    key_toks = set(key.split())
    if not key_toks:
        return None
    best_node: ProtocolStepNode | None = None
    best_score = 0.0
    for n in nodes:
        n_fp = set(_clause_fingerprint(n.raw_text).split())
        if not n_fp:
            continue
        overlap = len(key_toks & n_fp) / float(max(1, min(len(key_toks), len(n_fp))))
        if overlap > best_score:
            best_score = overlap
            best_node = n
    return best_node if best_score >= 0.5 else None


class RetroactiveClauseOrderRule:
    """Resolves and audits natural-language vs. causal execution-order inversions."""

    name = "RetroactiveClauseOrderRule"

    @classmethod
    def split_retroactive_sentence(
        cls, sentence: str
    ) -> tuple[str, str, str, str] | None:
        """If ``sentence`` has a temporal subordinate clause, return ``(first_clause, second_clause, kind, connective)``.

        ``first_clause`` is always the clause that MUST execute FIRST in wall-clock time,
        and ``second_clause`` is the clause that MUST execute SECOND.
        """
        s = sentence.strip().rstrip(".")
        if not s:
            return None

        m_fb = _FRONTED_BEFORE_RE.match(s)
        if m_fb and _ACTION_VERB_STEM_RE.search(m_fb.group("sub")) and _ACTION_VERB_STEM_RE.search(m_fb.group("main")):
            # "Prior to adding X, heat Y" -> main (heat) executes BEFORE sub (adding)
            return (
                m_fb.group("main").strip(),
                m_fb.group("sub").strip(),
                "DISCOURSE_BEFORE",
                m_fb.group("conn").lower(),
            )

        m_fa = _FRONTED_AFTER_RE.match(s)
        if m_fa and _ACTION_VERB_STEM_RE.search(m_fa.group("sub")) and _ACTION_VERB_STEM_RE.search(m_fa.group("main")):
            # "After incubating X, centrifuge Y" -> sub (incubating) executes BEFORE main (centrifuge)
            return (
                m_fa.group("sub").strip(),
                m_fa.group("main").strip(),
                "DISCOURSE_AFTER",
                m_fa.group("conn").lower(),
            )

        m_ma = _MID_AFTER_RE.match(s)
        if m_ma and _ACTION_VERB_STEM_RE.search(m_ma.group("sub")) and _ACTION_VERB_STEM_RE.search(m_ma.group("main")):
            # "Centrifuge Y after incubating X" / "Add buffer once column has been spun dry"
            # -> sub executes BEFORE main!
            return (
                m_ma.group("sub").strip(),
                m_ma.group("main").strip(),
                "DISCOURSE_AFTER",
                m_ma.group("conn").lower(),
            )

        m_mb = _MID_BEFORE_RE.match(s)
        if m_mb and _ACTION_VERB_STEM_RE.search(m_mb.group("sub")) and _ACTION_VERB_STEM_RE.search(m_mb.group("main")):
            # "Heat Y before adding X" -> main executes BEFORE sub
            return (
                m_mb.group("main").strip(),
                m_mb.group("sub").strip(),
                "DISCOURSE_BEFORE",
                m_mb.group("conn").lower(),
            )

        return None

    @classmethod
    def extract_constraints(cls, prose: str) -> list[DiscourseOrderConstraint]:
        constraints: list[DiscourseOrderConstraint] = []
        for seg in _split_top_level_sentences(prose):
            sub_res = cls.split_retroactive_sentence(seg)
            if sub_res is not None:
                c_first, c_second, kind, conn = sub_res
                constraints.append(
                    DiscourseOrderConstraint(
                        antecedent_key=_clause_fingerprint(c_first),
                        consequent_key=_clause_fingerprint(c_second),
                        edge_kind=kind,
                        connective=conn,
                        raw_sentence=seg.strip(),
                    )
                )
        return constraints

    def check(
        self,
        dag: ProtocolDAG,
        *,
        constraints: Sequence[DiscourseOrderConstraint] | None = None,
        reachability: dict[str, set[str]] | None = None,
    ) -> list[RuleViolation]:
        active_constraints = list(constraints or [])
        if not active_constraints:
            return []
        reach = reachability if reachability is not None else _compute_reachability(dag)
        violations: list[RuleViolation] = []

        for c in active_constraints:
            n_ant = _match_node_for_clause_key(dag.nodes, c.antecedent_key)
            n_con = _match_node_for_clause_key(dag.nodes, c.consequent_key)
            if n_ant is None or n_con is None or n_ant.node_id == n_con.node_id:
                continue
            if n_con.node_id not in reach.get(n_ant.node_id, set()):
                violations.append(
                    RuleViolation(
                        code="DISCOURSE_ORDER_INVERTED",
                        rule=self.name,
                        edge=(n_ant.node_id, n_con.node_id),
                        message=(
                            f"Retroactive clause ({c.connective!r} in {c.raw_sentence!r}) requires "
                            f"'{n_ant.node_id}' ({n_ant.op}) to execute strictly before "
                            f"'{n_con.node_id}' ({n_con.op}), but no directed path '{n_ant.node_id} ->+ {n_con.node_id}' exists."
                        ),
                    )
                )
        return violations


class PhaseSplitProvenanceRule:
    """Enforces derived-phase entity provenance continuity across phase-splitting operations."""

    name = "PhaseSplitProvenanceRule"

    @staticmethod
    def produced_phases_for_op(op: str, raw_text: str = "") -> list[str]:
        low_op = op.strip().lower()
        phases = list(PHASE_PRODUCER_OPS.get(low_op, ()))
        if (
            low_op in ("centrifuge", "spin", "filter")
            and re.search(r"\bcolumn\b", raw_text, re.IGNORECASE)
            and "flow-through" not in phases
        ):
            phases.append("flow-through")
        return phases

    def check(
        self,
        dag: ProtocolDAG,
        *,
        initial_entities: Iterable[str] | None = None,
        require_derived_lysate: bool = False,
        reachability: dict[str, set[str]] | None = None,
    ) -> list[RuleViolation]:
        reach = reachability if reachability is not None else _compute_reachability(dag)
        init_set = {e.strip().lower() for e in (initial_entities or ())}
        node_map = {n.node_id: n for n in dag.nodes}

        # Ancestors map: node_id -> set of strict causal predecessors
        ancestors: dict[str, set[str]] = {n.node_id: set() for n in dag.nodes}
        for u_id, dsts in reach.items():
            for v_id in dsts:
                if u_id != v_id and v_id in ancestors:
                    ancestors[v_id].add(u_id)

        any_lysate_producer = any(
            "lysate" in {pe.lower() for pe in n.produced_entities}
            for n in dag.nodes
        )

        violations: list[RuleViolation] = []
        for node in dag.nodes:
            marked_derived = {
                str(x).strip().lower()
                for x in node.params.get("derived_entities", [])
            }
            if node.params.get("lysate_derived") is True:
                marked_derived.add("lysate")

            for raw_ent in node.consumed_entities:
                ent_low = raw_ent.strip().lower()
                explicitly_marked = False
                if ent_low.startswith("derived:"):
                    ent_low = ent_low.split(":", 1)[1].strip()
                    explicitly_marked = True
                if ent_low in marked_derived:
                    explicitly_marked = True

                if ent_low in init_set:
                    continue

                requires_provenance = False
                if ent_low in STRICT_DERIVED_ENTITIES or ent_low == "lysate" and (
                    explicitly_marked or require_derived_lysate or any_lysate_producer
                ):
                    requires_provenance = True

                if not requires_provenance:
                    continue

                has_valid_ancestor = any(
                    ent_low in {pe.lower() for pe in node_map[anc_id].produced_entities}
                    for anc_id in ancestors.get(node.node_id, set())
                )
                if has_valid_ancestor:
                    continue

                other_producers = [
                    n.node_id
                    for n in dag.nodes
                    if n.node_id != node.node_id
                    and ent_low in {pe.lower() for pe in n.produced_entities}
                ]
                if other_producers:
                    prod_id = other_producers[0]
                    violations.append(
                        RuleViolation(
                            code="ENTITY_PROVENANCE_UNORDERED",
                            rule=self.name,
                            node_id=node.node_id,
                            edge=(prod_id, node.node_id),
                            message=(
                                f"Node '{node.node_id}' ({node.op}) consumes derived phase '{ent_low}' "
                                f"without causal path from producer '{prod_id}' ({node_map[prod_id].op})."
                            ),
                        )
                    )
                else:
                    violations.append(
                        RuleViolation(
                            code="ENTITY_PROVENANCE_ORPHAN",
                            rule=self.name,
                            node_id=node.node_id,
                            message=(
                                f"Node '{node.node_id}' ({node.op}: {node.raw_text!r}) consumes orphan "
                                f"derived phase entity '{ent_low}' with no phase-producing step in protocol."
                            ),
                        )
                    )
        return violations


# ---------------------------------------------------------------------------
# Formal ProtocolDAG Verifier
# ---------------------------------------------------------------------------


@dataclass
class VerificationReport:
    """Complete formal verification certificate for an ``autolab-protocol-dag/v1`` graph."""

    ok: bool
    violations: list[RuleViolation]
    rule_results: dict[str, bool]
    topological_witness_ok: bool
    provenance_ok: bool
    bernstein_confluence_ok: bool
    physical_params_ok: bool
    temporal_feasibility_ok: bool
    earliest_start_s: dict[str, float] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok

    @property
    def counterexamples(self) -> list[str]:
        return [v.to_counterexample() for v in self.violations]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "violations": [v.to_dict() for v in self.violations],
            "counterexamples": self.counterexamples,
            "rule_results": dict(self.rule_results),
            "topological_witness_ok": self.topological_witness_ok,
            "provenance_ok": self.provenance_ok,
            "bernstein_confluence_ok": self.bernstein_confluence_ok,
            "physical_params_ok": self.physical_params_ok,
            "temporal_feasibility_ok": self.temporal_feasibility_ok,
            "earliest_start_s": dict(self.earliest_start_s),
        }


def _compute_reachability(dag: ProtocolDAG) -> dict[str, set[str]]:
    node_ids = {n.node_id for n in dag.nodes}
    adj: dict[str, set[str]] = {nid: set() for nid in node_ids}
    for e in dag.edges:
        if e.src in node_ids and e.dst in node_ids and e.src != e.dst:
            adj[e.src].add(e.dst)

    reach: dict[str, set[str]] = {}
    for start in node_ids:
        visited: set[str] = set()
        queue: deque[str] = deque(adj[start])
        while queue:
            cur = queue.popleft()
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in adj.get(cur, ()):
                if nxt not in visited:
                    queue.append(nxt)
        reach[start] = visited
    return reach


def _find_cycle_witness(dag: ProtocolDAG) -> list[str] | None:
    node_ids = [n.node_id for n in dag.nodes]
    node_set = set(node_ids)
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    for e in dag.edges:
        if e.src in node_set and e.dst in node_set:
            adj[e.src].append(e.dst)

    color: dict[str, int] = {nid: 0 for nid in node_ids}  # 0=white, 1=gray, 2=black
    stack: list[str] = []
    pos_in_stack: dict[str, int] = {}

    def _dfs(u: str) -> list[str] | None:
        color[u] = 1
        pos_in_stack[u] = len(stack)
        stack.append(u)
        for v in adj[u]:
            if color[v] == 1:
                idx = pos_in_stack[v]
                return stack[idx:] + [v]
            if color[v] == 0:
                res = _dfs(v)
                if res is not None:
                    return res
        stack.pop()
        pos_in_stack.pop(u, None)
        color[u] = 2
        return None

    for nid in node_ids:
        if color[nid] == 0:
            witness = _dfs(nid)
            if witness is not None:
                return witness
    return None


def _verify_topological_rank_witness(dag: ProtocolDAG) -> list[RuleViolation]:
    violations: list[RuleViolation] = []
    node_map = {n.node_id: n for n in dag.nodes}
    if len(node_map) != len(dag.nodes):
        violations.append(
            RuleViolation(
                code="DUPLICATE_NODE_ID",
                rule="TopologicalRankAcyclicity",
                message="ProtocolDAG contains duplicate node_id entries.",
            )
        )

    ranks: dict[str, int] = {}
    for n in dag.nodes:
        r = dag.topological_rank.get(n.node_id, n.topological_rank)
        ranks[n.node_id] = int(r)
        if int(n.topological_rank) != int(r):
            violations.append(
                RuleViolation(
                    code="INCONSISTENT_TOPOLOGICAL_RANK",
                    rule="TopologicalRankAcyclicity",
                    node_id=n.node_id,
                    message=(
                        f"Node '{n.node_id}' has node.topological_rank={n.topological_rank} "
                        f"disagreeing with dag.topological_rank[{n.node_id!r}]={r}."
                    ),
                )
            )

    cycle_path = _find_cycle_witness(dag)
    if cycle_path is not None:
        violations.append(
            RuleViolation(
                code="TOPOLOGICAL_CYCLE",
                rule="TopologicalRankAcyclicity",
                edge=(cycle_path[-2], cycle_path[-1]) if len(cycle_path) >= 2 else None,
                message=f"Directed cycle detected in ProtocolDAG: {' -> '.join(cycle_path)}.",
            )
        )

    for e in dag.edges:
        if e.kind not in ALLOWED_DEPENDENCY_KINDS:
            violations.append(
                RuleViolation(
                    code="INVALID_EDGE_KIND",
                    rule="TopologicalRankAcyclicity",
                    edge=(e.src, e.dst),
                    message=f"Edge ({e.src} -> {e.dst}) has unsupported kind {e.kind!r}.",
                )
            )
        if e.src not in node_map or e.dst not in node_map:
            violations.append(
                RuleViolation(
                    code="DANGLING_EDGE_ENDPOINT",
                    rule="TopologicalRankAcyclicity",
                    edge=(e.src, e.dst),
                    message=f"Edge ({e.src} -> {e.dst}) references unknown node_id.",
                )
            )
            continue
        if e.src == e.dst:
            violations.append(
                RuleViolation(
                    code="SELF_LOOP_EDGE",
                    rule="TopologicalRankAcyclicity",
                    node_id=e.src,
                    edge=(e.src, e.dst),
                    message=f"Self-loop edge ({e.src} -> {e.dst}) violates strict acyclicity.",
                )
            )
            continue
        if not (ranks[e.src] < ranks[e.dst]):
            violations.append(
                RuleViolation(
                    code="INVALID_TOPOLOGICAL_RANK",
                    rule="TopologicalRankAcyclicity",
                    edge=(e.src, e.dst),
                    message=(
                        f"Topological rank witness failed on edge ({e.src} -> {e.dst}): "
                        f"tau({e.src})={ranks[e.src]} is not strictly less than tau({e.dst})={ranks[e.dst]}."
                    ),
                )
            )
    return violations


def _simulate_herbrand_schedule(
    nodes_by_id: Mapping[str, ProtocolStepNode],
    linearization: Sequence[str],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute a topological linearization over symbolic Herbrand vessel states."""
    vessel_state: dict[str, Any] = {}
    node_observations: dict[str, Any] = {}
    for nid in linearization:
        node = nodes_by_id[nid]
        all_res = sorted(set(node.reads_resources) | set(node.writes_resources))
        for r in all_res:
            vessel_state.setdefault(r, ("INIT", r))
        read_snapshot = tuple((r, vessel_state[r]) for r in sorted(node.reads_resources))
        node_observations[nid] = read_snapshot
        param_sig = json.dumps(node.params, sort_keys=True, default=str)
        for w in sorted(node.writes_resources):
            prev_w = vessel_state[w]
            vessel_state[w] = ("APPLY", nid, node.op, param_sig, prev_w, read_snapshot)
    return vessel_state, node_observations


def _enumerate_extremal_linearizations(dag: ProtocolDAG) -> tuple[list[str], list[str]]:
    """Construct forward-priority and reverse-priority topological linearizations."""
    node_ids = [n.node_id for n in dag.nodes]
    pos = {nid: idx for idx, nid in enumerate(node_ids)}
    adj: dict[str, list[str]] = {nid: [] for nid in node_ids}
    in_deg_base: dict[str, int] = {nid: 0 for nid in node_ids}
    seen: set[tuple[str, str]] = set()
    for e in dag.edges:
        if e.src in pos and e.dst in pos and e.src != e.dst and (e.src, e.dst) not in seen:
            seen.add((e.src, e.dst))
            adj[e.src].append(e.dst)
            in_deg_base[e.dst] += 1

    def _kahn(reverse: bool) -> list[str]:
        in_deg = dict(in_deg_base)
        ready = [nid for nid in node_ids if in_deg[nid] == 0]
        ready.sort(key=lambda x: -pos[x] if reverse else pos[x])
        order: list[str] = []
        while ready:
            cur = ready.pop(0)
            order.append(cur)
            for nxt in adj[cur]:
                in_deg[nxt] -= 1
                if in_deg[nxt] == 0:
                    ready.append(nxt)
            ready.sort(key=lambda x: -pos[x] if reverse else pos[x])
        return order

    return _kahn(False), _kahn(True)


def _verify_bernstein_hazards_and_confluence(
    dag: ProtocolDAG,
    reachability: dict[str, set[str]],
    *,
    is_acyclic: bool,
) -> list[RuleViolation]:
    violations: list[RuleViolation] = []
    nodes = dag.nodes
    n_count = len(nodes)

    for i in range(n_count):
        u = nodes[i]
        r_u = set(u.reads_resources)
        w_u = set(u.writes_resources)
        for j in range(i + 1, n_count):
            v = nodes[j]
            r_v = set(v.reads_resources)
            w_v = set(v.writes_resources)

            ordered = (v.node_id in reachability.get(u.node_id, set())) or (
                u.node_id in reachability.get(v.node_id, set())
            )
            if ordered:
                continue

            waw = sorted(w_u & w_v)
            raw_uv = sorted(w_u & r_v)
            war_uv = sorted(r_u & w_v)

            if waw:
                res = waw[0]
                violations.append(
                    RuleViolation(
                        code="BERNSTEIN_HAZARD_RACE",
                        rule="BernsteinHazardConfluence",
                        edge=(u.node_id, v.node_id),
                        message=(
                            f"Unordered WAW vessel hazard on resource '{res}' between concurrent "
                            f"nodes '{u.node_id}' ({u.op}) and '{v.node_id}' ({v.op})."
                        ),
                    )
                )
            elif raw_uv or war_uv:
                res = (raw_uv or war_uv)[0]
                hkind = "RAW" if raw_uv else "WAR"
                violations.append(
                    RuleViolation(
                        code="BERNSTEIN_HAZARD_RACE",
                        rule="BernsteinHazardConfluence",
                        edge=(u.node_id, v.node_id),
                        message=(
                            f"Unordered {hkind} vessel hazard on resource '{res}' between concurrent "
                            f"nodes '{u.node_id}' ({u.op}) and '{v.node_id}' ({v.op})."
                        ),
                    )
                )

    if is_acyclic and len(nodes) >= 2:
        lin_fwd, lin_rev = _enumerate_extremal_linearizations(dag)
        if len(lin_fwd) == len(nodes) and len(lin_rev) == len(nodes) and lin_fwd != lin_rev:
            node_map = {n.node_id: n for n in nodes}
            st_fwd, obs_fwd = _simulate_herbrand_schedule(node_map, lin_fwd)
            st_rev, obs_rev = _simulate_herbrand_schedule(node_map, lin_rev)
            if st_fwd != st_rev or obs_fwd != obs_rev:
                diff_vessels = sorted(
                    k for k in set(st_fwd) | set(st_rev) if st_fwd.get(k) != st_rev.get(k)
                )
                violations.append(
                    RuleViolation(
                        code="NON_CONFLUENT_LINEARIZATIONS",
                        rule="BernsteinHazardConfluence",
                        message=(
                            f"Topological linearizations {lin_fwd} vs {lin_rev} diverge on final "
                            f"vessel/observation state (conflicting resources: {diff_vessels})."
                        ),
                    )
                )

    return violations


def _verify_physical_bounds_and_stn_feasibility(
    dag: ProtocolDAG,
) -> tuple[list[RuleViolation], list[RuleViolation], dict[str, float]]:
    phys_violations: list[RuleViolation] = []
    temp_violations: list[RuleViolation] = []

    for n in dag.nodes:
        p = n.params
        for key in ("volume_ul", "duration_s", "speed_rcf", "speed_rpm", "mass_mg"):
            val = p.get(key)
            if val is not None and (not _is_finite_num(val) or float(val) < 0.0):
                phys_violations.append(
                    RuleViolation(
                        code="NEGATIVE_OR_NONFINITE_PARAMETER",
                        rule="PhysicalParameterBounds",
                        node_id=n.node_id,
                        message=(
                            f"Node '{n.node_id}' has invalid physical parameter "
                            f"{key}={val!r} (must be finite and >= 0)."
                        ),
                    )
                )
        vol_nl = p.get("volume_nl")
        if vol_nl is not None and (
            not isinstance(vol_nl, int) or isinstance(vol_nl, bool) or vol_nl < 0
        ):
            phys_violations.append(
                RuleViolation(
                    code="NEGATIVE_OR_NONFINITE_PARAMETER",
                    rule="PhysicalParameterBounds",
                    node_id=n.node_id,
                    message=(
                        f"Node '{n.node_id}' has invalid integer nanoliter volume_nl={vol_nl!r} "
                        "(must be non-negative int)."
                    ),
                )
            )

        temp_c = p.get("temp_c")
        if temp_c is not None and (
            not _is_finite_num(temp_c) or float(temp_c) < ABSOLUTE_ZERO_C
        ):
            phys_violations.append(
                RuleViolation(
                    code="BELOW_ABSOLUTE_ZERO",
                    rule="PhysicalParameterBounds",
                    node_id=n.node_id,
                    message=(
                        f"Node '{n.node_id}' has physically impossible temperature "
                        f"temp_c={temp_c!r} (< {ABSOLUTE_ZERO_C} C absolute zero)."
                    ),
                )
            )

        conc = p.get("concentration")
        if isinstance(conc, Mapping) and conc.get("value") is not None:
            cval = conc.get("value")
            if not _is_finite_num(cval) or float(cval) < 0.0:
                phys_violations.append(
                    RuleViolation(
                        code="NEGATIVE_OR_NONFINITE_PARAMETER",
                        rule="PhysicalParameterBounds",
                        node_id=n.node_id,
                        message=f"Node '{n.node_id}' has negative concentration value {cval!r}.",
                    )
                )
        elif isinstance(conc, (int, float)) and not isinstance(conc, bool):
            if not math.isfinite(float(conc)) or float(conc) < 0.0:
                phys_violations.append(
                    RuleViolation(
                        code="NEGATIVE_OR_NONFINITE_PARAMETER",
                        rule="PhysicalParameterBounds",
                        node_id=n.node_id,
                        message=f"Node '{n.node_id}' has negative concentration {conc!r}.",
                    )
                )

    node_map = {n.node_id: n for n in dag.nodes}
    z_anchor = "__TIME_ZERO__"
    stn_vertices = [z_anchor] + [n.node_id for n in dag.nodes]
    # Difference constraints x[dst] - x[src] <= weight
    stn_edges: list[tuple[str, str, float, str]] = []

    for n in dag.nodes:
        # t(n) >= 0  <=>  x[z] - x[n] <= 0
        stn_edges.append((n.node_id, z_anchor, 0.0, f"t({n.node_id})>=0"))

    for e in dag.edges:
        if not _is_finite_num(e.min_lag_s) or float(e.min_lag_s) < 0.0:
            temp_violations.append(
                RuleViolation(
                    code="NEGATIVE_TEMPORAL_LAG",
                    rule="BellmanFordTemporalFeasibility",
                    edge=(e.src, e.dst),
                    message=f"Edge ({e.src} -> {e.dst}) has invalid min_lag_s={e.min_lag_s!r} (< 0).",
                )
            )
            continue
        if e.max_lag_s is not None:
            if not _is_finite_num(e.max_lag_s) or float(e.max_lag_s) < 0.0:
                temp_violations.append(
                    RuleViolation(
                        code="NEGATIVE_TEMPORAL_LAG",
                        rule="BellmanFordTemporalFeasibility",
                        edge=(e.src, e.dst),
                        message=f"Edge ({e.src} -> {e.dst}) has invalid max_lag_s={e.max_lag_s!r} (< 0).",
                    )
                )
                continue
            if float(e.max_lag_s) < float(e.min_lag_s):
                temp_violations.append(
                    RuleViolation(
                        code="TEMPORAL_DEADLINE_INFEASIBLE",
                        rule="BellmanFordTemporalFeasibility",
                        edge=(e.src, e.dst),
                        message=(
                            f"Edge ({e.src} -> {e.dst}) has infeasible lag window "
                            f"[min_lag_s={e.min_lag_s}, max_lag_s={e.max_lag_s}]."
                        ),
                    )
                )
                continue

        if e.src not in node_map or e.dst not in node_map:
            continue
        dur_src_raw = node_map[e.src].params.get("duration_s")
        dur_src = (
            max(0.0, float(dur_src_raw))
            if (dur_src_raw is not None and _is_finite_num(dur_src_raw))
            else 0.0
        )
        # t(dst) - t(src) >= dur(src) + min_lag_s  <=>  x[src] - x[dst] <= -(dur(src) + min_lag_s)
        lb = dur_src + float(e.min_lag_s)
        stn_edges.append((e.dst, e.src, -lb, f"{e.src}->{e.dst} min_lag_s={e.min_lag_s}"))
        if e.max_lag_s is not None:
            # t(dst) - t(src) <= dur(src) + max_lag_s  <=>  x[dst] - x[src] <= dur(src) + max_lag_s
            ub = dur_src + float(e.max_lag_s)
            stn_edges.append((e.src, e.dst, ub, f"{e.src}->{e.dst} max_lag_s={e.max_lag_s}"))

    if temp_violations:
        return phys_violations, temp_violations, {}

    # Bellman-Ford negative-cycle detection + shortest paths TO z_anchor (reversed graph from z_anchor)
    dist: dict[str, float] = {v: 0.0 for v in stn_vertices}
    v_count = len(stn_vertices)
    neg_cycle_desc: str | None = None
    for it in range(v_count):
        updated = False
        for u, v, w, desc in stn_edges:
            if dist[u] + w < dist[v] - 1e-12:
                dist[v] = dist[u] + w
                updated = True
                if it == v_count - 1:
                    neg_cycle_desc = desc
        if not updated:
            break

    if neg_cycle_desc is not None:
        temp_violations.append(
            RuleViolation(
                code="TEMPORAL_DEADLINE_INFEASIBLE",
                rule="BellmanFordTemporalFeasibility",
                message=(
                    "Bellman-Ford Simple Temporal Network detected a negative-weight cycle: "
                    f"[min_lag_s, max_lag_s] deadlines are mutually infeasible ({neg_cycle_desc})."
                ),
            )
        )
        return phys_violations, temp_violations, {}

    # Compute pointwise-earliest feasible start times t_min(u) = -dist_to_z[u]
    dist_to_z: dict[str, float] = {v: float("inf") for v in stn_vertices}
    dist_to_z[z_anchor] = 0.0
    for _ in range(v_count - 1):
        changed = False
        for u, v, w, _ in stn_edges:
            # Forward edge u -> v of weight w means reversed edge v -> u of weight w
            if math.isfinite(dist_to_z[v]) and dist_to_z[v] + w < dist_to_z[u] - 1e-12:
                dist_to_z[u] = dist_to_z[v] + w
                changed = True
        if not changed:
            break

    earliest_schedule = {
        n.node_id: round(max(0.0, -dist_to_z[n.node_id]), 6)
        for n in dag.nodes
        if math.isfinite(dist_to_z[n.node_id])
    }
    return phys_violations, temp_violations, earliest_schedule


def verify_prose_protocol_dag(
    dag: ProtocolDAG,
    *,
    discourse_constraints: Sequence[DiscourseOrderConstraint] | None = None,
    raw_prose: str | None = None,
    initial_entities: Iterable[str] | None = None,
    require_derived_lysate: bool = False,
    raise_on_error: bool = False,
) -> VerificationReport:
    """Formally verify a ``ProtocolDAG`` across discourse rules and formal invariants.

    Verifies:
      1. ``ShorthandCanonicalizationRule``, ``VagueParameterRejectionRule``,
         ``RetroactiveClauseOrderRule``, and ``PhaseSplitProvenanceRule``.
      2. Strict topological rank witness ``tau(u) < tau(v)`` for every edge ``(u, v)``.
      3. Derived-phase entity provenance continuity across causal ancestors.
      4. Bernstein ``RAW``/``WAR``/``WAW`` vessel hazard completeness and confluence
         across extremal topological linearizations.
      5. Non-negative physical parameter bounds, ``temp_c >= -273.15 C``, and
         Bellman-Ford ``[min_lag_s, max_lag_s]`` Simple Temporal Network feasibility.
    """
    shorthand_rule = ShorthandCanonicalizationRule()
    vague_rule = VagueParameterRejectionRule()
    retro_rule = RetroactiveClauseOrderRule()
    phase_rule = PhaseSplitProvenanceRule()

    topo_violations = _verify_topological_rank_witness(dag)
    is_acyclic = not any(
        v.code in ("TOPOLOGICAL_CYCLE", "SELF_LOOP_EDGE", "DANGLING_EDGE_ENDPOINT")
        for v in topo_violations
    )
    reachability = _compute_reachability(dag)

    shorthand_violations = shorthand_rule.check(dag)
    vague_violations = vague_rule.check(dag, raw_prose=raw_prose)
    retro_violations = retro_rule.check(
        dag,
        constraints=discourse_constraints,
        reachability=reachability,
    )
    phase_violations = phase_rule.check(
        dag,
        initial_entities=initial_entities,
        require_derived_lysate=require_derived_lysate,
        reachability=reachability,
    )
    bernstein_violations = _verify_bernstein_hazards_and_confluence(
        dag,
        reachability,
        is_acyclic=is_acyclic,
    )
    phys_violations, stn_violations, earliest_start_s = _verify_physical_bounds_and_stn_feasibility(
        dag
    )

    all_violations = (
        topo_violations
        + shorthand_violations
        + vague_violations
        + retro_violations
        + phase_violations
        + bernstein_violations
        + phys_violations
        + stn_violations
    )

    rule_results = {
        shorthand_rule.name: len(shorthand_violations) == 0,
        vague_rule.name: len(vague_violations) == 0,
        retro_rule.name: len(retro_violations) == 0,
        phase_rule.name: len(phase_violations) == 0,
        "TopologicalRankAcyclicity": len(topo_violations) == 0,
        "BernsteinHazardConfluence": len(bernstein_violations) == 0,
        "PhysicalParameterBounds": len(phys_violations) == 0,
        "BellmanFordTemporalFeasibility": len(stn_violations) == 0,
    }

    report = VerificationReport(
        ok=len(all_violations) == 0,
        violations=all_violations,
        rule_results=rule_results,
        topological_witness_ok=len(topo_violations) == 0,
        provenance_ok=len(phase_violations) == 0,
        bernstein_confluence_ok=len(bernstein_violations) == 0,
        physical_params_ok=len(phys_violations) == 0,
        temporal_feasibility_ok=len(stn_violations) == 0,
        earliest_start_s=earliest_start_s,
    )
    if raise_on_error and not report.ok:
        raise ProtocolVerificationError(
            "ProtocolDAG verification failed: " + "; ".join(report.counterexamples),
            report=report,
        )
    return report


# ---------------------------------------------------------------------------
# Pluggable Stdlib HTTPS JSON-Schema LLM Adapter
# ---------------------------------------------------------------------------


PROTOCOL_DAG_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["protocol_id", "nodes", "edges"],
    "properties": {
        "protocol_id": {"type": "string"},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "node_id",
                    "op",
                    "raw_text",
                    "reads_resources",
                    "writes_resources",
                    "produced_entities",
                    "consumed_entities",
                    "params",
                ],
                "properties": {
                    "node_id": {"type": "string"},
                    "op": {"type": "string"},
                    "raw_text": {"type": "string"},
                    "reads_resources": {"type": "array", "items": {"type": "string"}},
                    "writes_resources": {"type": "array", "items": {"type": "string"}},
                    "produced_entities": {"type": "array", "items": {"type": "string"}},
                    "consumed_entities": {"type": "array", "items": {"type": "string"}},
                    "params": {
                        "type": "object",
                        "properties": {
                            "volume_nl": {"type": ["integer", "null"]},
                            "volume_ul": {"type": ["number", "null"]},
                            "temp_c": {"type": ["number", "null"]},
                            "duration_s": {"type": ["number", "null"]},
                            "speed_rcf": {"type": ["number", "null"]},
                            "speed_rpm": {"type": ["number", "null"]},
                        },
                    },
                },
            },
        },
        "edges": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["src", "dst", "kind"],
                "properties": {
                    "src": {"type": "string"},
                    "dst": {"type": "string"},
                    "kind": {"type": "string", "enum": sorted(ALLOWED_DEPENDENCY_KINDS)},
                    "resource": {"type": ["string", "null"]},
                    "min_lag_s": {"type": "number"},
                    "max_lag_s": {"type": ["number", "null"]},
                },
            },
        },
    },
}

_SYSTEM_PROMPT = (
    "You are a formal wet-lab protocol compiler emitting autolab-protocol-dag/v1 JSON. "
    "Resolve retroactive temporal clauses (after/once/prior to/before) into true causal execution "
    "order, emit parallel PHASE_SPLIT branches for centrifuge supernatant/pellet separations, "
    "canonicalize RT=25.0 C, ice/on ice/ice-bath=4.0 C, dry ice=-78.0 C, O/N/overnight=43200.0 s, "
    "volumes into integer volume_nl and float volume_ul, and NEVER hallucinate missing numbers."
)


class LLMProseDAGBackend:
    """Pluggable stdlib ``urllib.request`` HTTPS JSON-schema LLM adapter + callable hook.

    Supports:
      - ``provider="offline"``: uses deterministic wet-lab discourse compiler directly.
      - ``provider="openai"``: OpenAI-compatible ``/v1/chat/completions`` with ``OPENAI_API_KEY``.
      - ``provider="gemini"``: Gemini ``generateContent`` with ``GEMINI_API_KEY``.
      - ``provider="anthropic"``: Anthropic ``/v1/messages`` structured tool schema with ``ANTHROPIC_API_KEY``.
      - ``callable_fn``: Custom Python callable ``fn(prompt, feedback, attempt)`` (or 1-arg / 2-arg)
        for offline unit testing and mock CEGAR repair injection.
    """

    # Only the local backends have a fixed model name. HTTP providers need an explicit
    # ``model`` or the ``LLM_MODEL`` environment variable; no vendor model is assumed.
    LOCAL_MODELS: ClassVar[dict[str, str]] = {
        "offline": "deterministic-discourse-v1",
        "callable": "custom",
    }

    def __init__(
        self,
        *,
        provider: str = "offline",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout_s: float = 30.0,
        callable_fn: Callable[..., Any] | None = None,
    ) -> None:
        prov = provider.strip().lower()
        if callable_fn is not None and prov == "offline":
            prov = "callable"
        if prov not in ("offline", "callable", "openai", "gemini", "anthropic"):
            raise ValueError(f"Unsupported LLMProseDAGBackend provider: {provider!r}")
        self.provider = prov
        if prov in self.LOCAL_MODELS:
            self.model = model or self.LOCAL_MODELS[prov]
        else:
            self.model = _resolve_llm_model(model)
        self.api_key = api_key
        self.base_url = base_url
        self.timeout_s = float(timeout_s)
        self.callable_fn = callable_fn

    @property
    def is_active(self) -> bool:
        return self.provider != "offline" or self.callable_fn is not None

    def _resolve_api_key(self) -> str:
        if self.api_key:
            return self.api_key
        env_map = {
            "openai": "OPENAI_API_KEY",
            "gemini": "GEMINI_API_KEY",
            "anthropic": "ANTHROPIC_API_KEY",
        }
        env_var = env_map.get(self.provider, "")
        val = os.environ.get(env_var, "").strip() if env_var else ""
        if not val:
            raise ProtocolCompilationError(
                f"Missing API key for provider={self.provider!r} (expected env {env_var})."
            )
        return val

    @staticmethod
    def build_user_prompt(
        prose: str,
        *,
        protocol_id: str,
        grounded_spans: Sequence[Mapping[str, Any]],
        feedback: Sequence[str] | None = None,
        attempt: int = 0,
    ) -> str:
        sections = [
            f"Protocol ID: {protocol_id}",
            f"Attempt: {attempt}",
            f"Grounded BIOES Spans: {json.dumps(list(grounded_spans))}",
            f"Wet-Lab Prose:\n{prose}",
        ]
        if feedback:
            sections.append(
                "Formal Verifier Counterexamples from Previous Attempt (MUST REPAIR):\n"
                + "\n".join(f"- {item}" for item in feedback)
            )
        return "\n\n".join(sections)

    def build_http_request(self, user_prompt: str) -> urllib.request.Request:
        """Construct the stdlib ``urllib.request.Request`` with structured JSON-schema enforcement."""
        key = self._resolve_api_key()
        if self.provider == "openai":
            url = self.base_url or "https://api.openai.com/v1/chat/completions"
            body = {
                "model": self.model,
                "temperature": 0.0,
                "messages": [
                    {"role": "system", "content": _SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                "response_format": {
                    "type": "json_schema",
                    "json_schema": {
                        "name": "autolab_protocol_dag_v1",
                        "strict": True,
                        "schema": PROTOCOL_DAG_JSON_SCHEMA,
                    },
                },
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {key}",
            }
            return urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )

        if self.provider == "gemini":
            url = (
                self.base_url
                or f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
            )
            gemini_schema = {
                "type": "OBJECT",
                "required": ["protocol_id", "nodes", "edges"],
                "properties": {
                    "protocol_id": {"type": "STRING"},
                    "nodes": {"type": "ARRAY", "items": {"type": "OBJECT"}},
                    "edges": {"type": "ARRAY", "items": {"type": "OBJECT"}},
                },
            }
            body = {
                "systemInstruction": {"parts": [{"text": _SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                    "responseSchema": gemini_schema,
                },
            }
            headers = {
                "Content-Type": "application/json",
                "x-goog-api-key": key,
            }
            return urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )

        if self.provider == "anthropic":
            url = self.base_url or "https://api.anthropic.com/v1/messages"
            body = {
                "model": self.model,
                "max_tokens": 4096,
                "temperature": 0.0,
                "system": _SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_prompt}],
                "tools": [
                    {
                        "name": "emit_protocol_dag",
                        "description": "Emit canonical autolab-protocol-dag/v1 JSON.",
                        "input_schema": PROTOCOL_DAG_JSON_SCHEMA,
                    }
                ],
                "tool_choice": {"type": "tool", "name": "emit_protocol_dag"},
            }
            headers = {
                "Content-Type": "application/json",
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
            }
            return urllib.request.Request(
                url,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )

        raise ValueError(f"build_http_request() is not supported for provider={self.provider!r}")

    @staticmethod
    def _extract_provider_json(provider: str, response_obj: Mapping[str, Any]) -> dict[str, Any]:
        if provider == "openai":
            choices = response_obj.get("choices") or []
            content = choices[0]["message"]["content"]
            return json.loads(content) if isinstance(content, str) else dict(content)
        if provider == "gemini":
            cands = response_obj.get("candidates") or []
            parts = cands[0]["content"]["parts"]
            text = parts[0]["text"]
            return json.loads(text) if isinstance(text, str) else dict(text)
        if provider == "anthropic":
            blocks = response_obj.get("content") or []
            for blk in blocks:
                if isinstance(blk, Mapping) and blk.get("type") == "tool_use":
                    return dict(blk["input"])
                if isinstance(blk, Mapping) and blk.get("type") == "text":
                    return json.loads(str(blk["text"]))
        raise ProtocolCompilationError(f"Unable to parse structured JSON from {provider} response.")

    def generate(
        self,
        prose: str,
        *,
        protocol_id: str = "protocol_001",
        grounded_spans: Sequence[Mapping[str, Any]] = (),
        feedback: Sequence[str] | None = None,
        attempt: int = 0,
    ) -> dict[str, Any]:
        """Generate a candidate ``ProtocolDAG`` dictionary via callable or stdlib HTTPS."""
        user_prompt = self.build_user_prompt(
            prose,
            protocol_id=protocol_id,
            grounded_spans=grounded_spans,
            feedback=feedback,
            attempt=attempt,
        )
        if self.callable_fn is not None:
            sig = inspect.signature(self.callable_fn)
            params = list(sig.parameters.values())
            has_varargs = any(
                p.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
                for p in params
            )
            positional = [
                p
                for p in params
                if p.kind
                in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            if has_varargs or len(positional) >= 3:
                raw_out = self.callable_fn(prose, list(feedback) if feedback else [], attempt)
            elif len(positional) == 2:
                raw_out = self.callable_fn(prose, list(feedback) if feedback else [])
            else:
                raw_out = self.callable_fn(user_prompt)

            if isinstance(raw_out, ProtocolDAG):
                return raw_out.to_dict()
            if isinstance(raw_out, str):
                return dict(json.loads(raw_out))
            if isinstance(raw_out, Mapping):
                return dict(raw_out)
            raise ProtocolCompilationError(
                f"Custom LLM callable returned unsupported type {type(raw_out).__name__}."
            )

        req = self.build_http_request(user_prompt)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, ValueError) as exc:
            raise ProtocolCompilationError(
                f"LLMProseDAGBackend ({self.provider}) HTTPS call failed: {exc}"
            ) from exc
        return self._extract_provider_json(self.provider, payload)


# ---------------------------------------------------------------------------
# Deterministic Wet-Lab Discourse Parser & Compiler + CEGAR Loop
# ---------------------------------------------------------------------------


_TOP_SENTENCE_SPLIT_RE = re.compile(
    r"(?:[;\n]+|\.(?=\s+[A-Z]|\s+\d+[.):]|\s*$))"
)
_STEP_NUMBER_PREFIX_RE = re.compile(r"^\s*(?:step\s+)?\d+[.):]\s*", re.IGNORECASE)

_PARALLEL_INFIX_RE = re.compile(
    r"\s*(?:,\s*)?\b(?:while|whilst|meanwhile\s*,?|in\s+parallel\s*,?|simultaneously\s*,?|"
    r"at\s+the\s+same\s+time\s*,?|concurrently\s*,?)\s+",
    re.IGNORECASE,
)
_PARALLEL_LEADING_RE = re.compile(
    r"^\s*(?:meanwhile|in\s+parallel|simultaneously|at\s+the\s+same\s+time|concurrently)\b\s*,?\s*",
    re.IGNORECASE,
)
_SEQUENTIAL_LEADING_RE = re.compile(
    r"^\s*(?:then|next|afterwards?|subsequently|finally)\b\s*,?\s*",
    re.IGNORECASE,
)
_SEQUENTIAL_INFIX_RE = re.compile(
    r"(?:,\s*|\s+)\b(?:then|next|afterwards?|subsequently|finally)\b\s*,?\s*",
    re.IGNORECASE,
)
_AND_VERB_SPLIT_RE = re.compile(
    r"(?:,\s*|\s+)\band\s+(?=(?:add|dispense|pipette|aspirate|transfer|incubate|heat|warm|"
    r"cool|chill|centrifuge|spin|pellet|vortex|mix|resuspend|wash|rinse|elute|filter|lyse|"
    r"sonicate|discard|decant|combine|pool)\b)",
    re.IGNORECASE,
)

_EXPLICIT_VESSEL_RE = re.compile(
    r"\b(?P<kind>[Tt]ube|[Pp]late|[Ww]ell|[Cc]olumn|[Ss]pin\s+[Cc]olumn|[Ff]lask|[Vv]ial|[Ss]ample|[Vv]essel)"
    r"(?:\s+(?P<id>[A-Z]\d{0,2}|\d{1,3})\b(?!(?:\s*(?:min|sec|hr|uL|mL|nL|mg|xg|rpm)\b)))?",
)
_SEPARATE_TUBE_NEW_RE = re.compile(
    r"\b(?:in|into|to)\s+(?:a\s+separate|another|a\s+fresh|a\s+second|a\s+new)\s+(?P<kind>tube|plate|vial|vessel)\b",
    re.IGNORECASE,
)
_SEPARATE_TUBE_REF_RE = re.compile(
    r"\b(?:the|that)\s+(?:separate|second|other|fresh)\s+(?:tube|plate|vial|vessel)\b",
    re.IGNORECASE,
)
_BOTH_VESSELS_RE = re.compile(
    r"\b(?:both|all)\s+(?:tubes?|vessels?|samples?|fractions?|plates?)\b",
    re.IGNORECASE,
)

_REPEAT_COUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?P<n>[1-9]\d?)\s*[x×]\b(?!\s*(?:g\b|10\s*\^|buffer\b|pbs\b|tbs\b|tae\b|tbe\b|"
        r"ssc\b|sds\b|stock\b|master\s*mix\b|mix\b|solution\b|dye\b))",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?P<n>[1-9]\d?)\s+times\b", re.IGNORECASE),
)
_REPEAT_WORD_RE = re.compile(r"\b(?P<word>twice|thrice)\b", re.IGNORECASE)

_OP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("centrifuge", re.compile(r"\b(?:centrifug\w*|microfug\w*)\b|^\s*pellet\b", re.IGNORECASE)),
    ("spin", re.compile(r"\b(?:spin(?:s|ning)?|spun)\b", re.IGNORECASE)),
    ("resuspend", re.compile(r"\b(?:resuspend\w*|suspend\w*)\b", re.IGNORECASE)),
    ("wash", re.compile(r"\b(?:wash\w*|rins\w*)\b", re.IGNORECASE)),
    ("elute", re.compile(r"\belut(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("filter", re.compile(r"\bfilter(?:s|ed|ing)?\b", re.IGNORECASE)),
    ("lyse", re.compile(r"\blys(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("sonicate", re.compile(r"\bsonicat\w*\b", re.IGNORECASE)),
    ("discard", re.compile(r"\b(?:discard\w*|decant\w*)\b", re.IGNORECASE)),
    ("combine", re.compile(r"\b(?:combin\w*|pool\w*)\b", re.IGNORECASE)),
    ("aspirate", re.compile(r"\baspirat\w*\b", re.IGNORECASE)),
    ("dispense", re.compile(r"\bdispens\w*\b", re.IGNORECASE)),
    ("transfer", re.compile(r"\b(?:transfer\w*|aliquot\w*)\b", re.IGNORECASE)),
    ("vortex", re.compile(r"\bvortex\w*\b", re.IGNORECASE)),
    ("heat", re.compile(r"\b(?:pre-?heat\w*|heat\w*|boil\w*|warm\w*)\b", re.IGNORECASE)),
    ("cool", re.compile(r"\b(?:pre-?chill\w*|pre-?cool\w*|chill\w*|cool\w*|thaw\w*)\b", re.IGNORECASE)),
    ("incubate", re.compile(r"\bincubat\w*\b", re.IGNORECASE)),
    ("mix", re.compile(r"\b(?:mix\w*|invert\w*|stir\w*|shak\w*)\b", re.IGNORECASE)),
    ("add", re.compile(r"\b(?:add(?:s|ed|ing)?|pipett\w*)\b", re.IGNORECASE)),
)


def _split_top_level_sentences(prose: str) -> list[str]:
    out: list[str] = []
    for chunk in _TOP_SENTENCE_SPLIT_RE.split(prose):
        cleaned = _STEP_NUMBER_PREFIX_RE.sub("", chunk).strip().rstrip(".")
        if cleaned:
            out.append(cleaned)
    return out


def _detect_op(clause: str) -> str:
    s = clause.strip()
    for op_name, pat in _OP_PATTERNS:
        if pat.search(s):
            return op_name
    return "step"


def _detect_repeat_count(clause: str) -> int:
    for pat in _REPEAT_COUNT_PATTERNS:
        m = pat.search(clause)
        if m:
            return max(1, int(m.group("n")))
    m_w = _REPEAT_WORD_RE.search(clause)
    if m_w:
        return 2 if m_w.group("word").lower() == "twice" else 3
    return 1


def _canonical_vessel_name(kind: str, ident: str | None) -> str:
    k_clean = re.sub(r"\s+", "_", kind.strip().title())
    if k_clean == "Spin_Column":
        k_clean = "Column"
    if ident:
        i_clean = ident.strip()
        if len(i_clean) == 1 and i_clean.isalpha():
            i_clean = i_clean.upper()
        return f"{k_clean}_{i_clean}"
    if k_clean == "Column":
        return "Column_1"
    return ""


def _extract_explicit_vessels(clause: str) -> list[str]:
    vessels: list[str] = []
    for m in _EXPLICIT_VESSEL_RE.finditer(clause):
        kind = m.group("kind")
        ident = m.group("id")
        if ident is None and kind.lower() not in ("column", "spin column"):
            continue
        cname = _canonical_vessel_name(kind, ident)
        if cname and cname not in vessels:
            vessels.append(cname)
    return vessels


def _extract_consumed_derived_entities(clause: str, op: str) -> list[str]:
    consumed: list[str] = []
    low = clause.strip().lower()
    if re.search(r"\bsupernatant\b", low):
        consumed.append("supernatant")
    # "pellet" as a noun (not clause-initial imperative verb "Pellet cells...")
    if re.search(r"(?:\b(?:the|this|that|washed|cell|in|into|from|of)\s+pellet\b)", low) or (
        op != "centrifuge" and re.search(r"\bpellet\b", low) and not low.startswith("pellet ")
    ):
        consumed.append("pellet")
    if re.search(r"\bfiltrate\b", low):
        consumed.append("filtrate")
    if re.search(r"\bretentate\b", low):
        consumed.append("retentate")
    if re.search(r"\beluate\b", low):
        consumed.append("eluate")
    if re.search(r"\bflow[- ]through\b", low):
        consumed.append("flow-through")
    if re.search(r"\blysate\b", low) and op not in ("lyse", "sonicate"):
        consumed.append("lysate")
    return _dedupe_preserve_order(consumed)


@dataclass
class _ClauseSpec:
    text: str
    parallel_group: int
    explicit_barrier_from_prev: bool = False
    retro_edge_from_idx: int | None = None
    retro_edge_kind: str | None = None
    shared_vessel_peer_idx: int | None = None


@dataclass
class CompilationTrace:
    """Audit trail of candidate generation, verifier counterexamples, and CEGAR repairs."""

    attempts: int
    repaired: bool
    feedback_history: list[list[str]]
    final_report: VerificationReport


class ProseProtocolDAGCompiler:
    """Discourse-aware compiler from non-standard wet-lab prose to ``ProtocolDAG``."""

    def __init__(
        self,
        *,
        llm_backend: LLMProseDAGBackend | Callable[..., Any] | None = None,
        tagger: LinearChainSpanTagger | None = None,
        tagger_bundle_path: Path | str | None = None,
        max_repairs: int = 3,
        unroll_repeats: bool = True,
        enable_symbolic_cegar: bool = True,
    ) -> None:
        if max_repairs < 0:
            raise ValueError("max_repairs must be >= 0")
        if callable(llm_backend) and not isinstance(llm_backend, LLMProseDAGBackend):
            self.llm_backend = LLMProseDAGBackend(callable_fn=llm_backend)
        else:
            self.llm_backend = llm_backend or LLMProseDAGBackend(provider="offline")

        if tagger is not None:
            self.tagger = tagger
        elif tagger_bundle_path is not None:
            self.tagger = load_tagger_bundle(tagger_bundle_path)
        else:
            self.tagger = None

        self.max_repairs = int(max_repairs)
        self.unroll_repeats = bool(unroll_repeats)
        self.enable_symbolic_cegar = bool(enable_symbolic_cegar)
        self.last_trace: CompilationTrace | None = None

    def _decompose_prose_into_clauses(self, prose: str) -> list[_ClauseSpec]:
        top_sentences = _split_top_level_sentences(prose)
        specs: list[_ClauseSpec] = []
        current_group = 0

        for raw_sent in top_sentences:
            sent = raw_sent.strip()
            if not sent:
                continue

            is_leading_parallel = bool(_PARALLEL_LEADING_RE.match(sent))
            if is_leading_parallel:
                sent = _PARALLEL_LEADING_RE.sub("", sent).strip()

            is_leading_seq = bool(_SEQUENTIAL_LEADING_RE.match(sent))
            if is_leading_seq:
                sent = _SEQUENTIAL_LEADING_RE.sub("", sent).strip()

            if not is_leading_parallel and specs:
                current_group += 1

            # 1. Check infix parallel split ("transfer supernatant to Tube B while resuspending pellet...")
            par_parts = [p.strip() for p in _PARALLEL_INFIX_RE.split(sent) if p.strip()]
            if len(par_parts) > 1 and all(_ACTION_VERB_STEM_RE.search(p) for p in par_parts):
                for p_idx, part in enumerate(par_parts):
                    specs.append(
                        _ClauseSpec(
                            text=part,
                            parallel_group=current_group,
                            explicit_barrier_from_prev=(is_leading_seq and p_idx == 0),
                        )
                    )
                continue

            # 2. Check retroactive subordinate clauses ("B after A", "Prior to B, A", "B once A")
            retro = RetroactiveClauseOrderRule.split_retroactive_sentence(sent)
            if retro is not None:
                c_first, c_second, edge_kind, _ = retro
                idx_first = len(specs)
                specs.append(
                    _ClauseSpec(
                        text=c_first,
                        parallel_group=current_group,
                        explicit_barrier_from_prev=is_leading_seq,
                        shared_vessel_peer_idx=idx_first + 1,
                    )
                )
                current_group += 1
                specs.append(
                    _ClauseSpec(
                        text=c_second,
                        parallel_group=current_group,
                        explicit_barrier_from_prev=True,
                        retro_edge_from_idx=idx_first,
                        retro_edge_kind=edge_kind,
                        shared_vessel_peer_idx=idx_first,
                    )
                )
                continue

            # 3. Check sequential infix ("..., then ...") and coordinating verb splits ("... and vortex ...")
            seq_chunks = [c.strip() for c in _SEQUENTIAL_INFIX_RE.split(sent) if c.strip()]
            expanded_chunks: list[tuple[str, bool]] = []
            for s_i, sc in enumerate(seq_chunks):
                sub_ands = [a.strip() for a in _AND_VERB_SPLIT_RE.split(sc) if a.strip()]
                for a_i, sa in enumerate(sub_ands):
                    has_seq = (s_i > 0) or (a_i > 0) or (is_leading_seq and s_i == 0 and a_i == 0)
                    expanded_chunks.append((sa, has_seq))

            for c_i, (chunk_txt, has_seq) in enumerate(expanded_chunks):
                if c_i > 0:
                    current_group += 1
                specs.append(
                    _ClauseSpec(
                        text=chunk_txt,
                        parallel_group=current_group,
                        explicit_barrier_from_prev=has_seq,
                    )
                )

        return specs

    def _compile_offline_discourse_dag(
        self,
        prose: str,
        *,
        protocol_id: str,
    ) -> ProtocolDAG:
        specs = self._decompose_prose_into_clauses(prose)
        if not specs:
            raise ProtocolCompilationError("Cannot compile empty wet-lab protocol prose.")

        # Pre-scan explicit vessels per clause so retroactive pairs can inherit shared vessels
        clause_explicit_vessels: list[list[str]] = [
            _extract_explicit_vessels(sp.text) for sp in specs
        ]
        all_known_vessels: set[str] = {v for vs in clause_explicit_vessels for v in vs}

        default_primary = "Tube_A"
        if not all_known_vessels and any("column" in sp.text.lower() for sp in specs):
            default_primary = "Column_1"
        all_known_vessels.add(default_primary)

        def _allocate_separate_vessel() -> str:
            for suffix in ("B", "C", "D", "E", "F"):
                cand = f"Tube_{suffix}"
                if cand not in all_known_vessels:
                    all_known_vessels.add(cand)
                    return cand
            cand = f"Tube_{len(all_known_vessels) + 1}"
            all_known_vessels.add(cand)
            return cand

        separate_vessel_alias: str | None = None
        active_vessel = default_primary
        phase_origin_node: dict[str, str] = {}
        phase_host_vessel: dict[str, str] = {}

        nodes: list[ProtocolStepNode] = []
        edges: list[DependencyEdge] = []
        spec_to_node_ids: dict[int, list[str]] = {}
        group_to_node_ids: dict[int, list[str]] = defaultdict(list)

        for s_idx, sp in enumerate(specs):
            txt = sp.text
            op = _detect_op(txt)
            explicit_vs = list(clause_explicit_vessels[s_idx])

            # Resolve "in a separate tube" vs "the separate tube"
            if _SEPARATE_TUBE_NEW_RE.search(txt):
                sep_v = _allocate_separate_vessel()
                separate_vessel_alias = sep_v
                if sep_v not in explicit_vs:
                    explicit_vs.append(sep_v)
            elif _SEPARATE_TUBE_REF_RE.search(txt) and separate_vessel_alias is not None:
                if separate_vessel_alias not in explicit_vs:
                    explicit_vs.insert(0, separate_vessel_alias)

            # Inherit vessel from retroactive matrix/subordinate partner when omitted
            if not explicit_vs and sp.shared_vessel_peer_idx is not None:
                peer_vs = clause_explicit_vessels[sp.shared_vessel_peer_idx]
                if peer_vs:
                    explicit_vs = list(peer_vs)

            consumed_ents = _extract_consumed_derived_entities(txt, op)
            produced_ents = PhaseSplitProvenanceRule.produced_phases_for_op(op, txt)

            # Determine reads_resources and writes_resources
            reads_res: list[str] = []
            writes_res: list[str] = []

            if _BOTH_VESSELS_RE.search(txt):
                known_sorted = sorted(all_known_vessels)
                reads_res = list(known_sorted)
                writes_res = list(known_sorted)
            elif op in ("combine", "pool"):
                if len(explicit_vs) >= 2:
                    # "combine Tube B into Tube A" -> last vessel is destination when "into/to" used
                    m_dest = re.search(
                        r"\b(?:into|to|in)\s+(?P<kind>Tube|Plate|Well|Column|Flask|Vial|Sample|Vessel)\s+(?P<id>[A-Za-z0-9]{1,4})\b",
                        txt,
                        re.IGNORECASE,
                    )
                    dest_v = (
                        _canonical_vessel_name(m_dest.group("kind"), m_dest.group("id"))
                        if m_dest
                        else explicit_vs[-1]
                    )
                    reads_res = _dedupe_preserve_order(explicit_vs)
                    writes_res = [dest_v]
                    active_vessel = dest_v
                else:
                    # Join active phase vessels or all active tubes
                    src_vessels = sorted(set(phase_host_vessel.values()) | all_known_vessels)
                    dest_v = explicit_vs[0] if explicit_vs else default_primary
                    reads_res = _dedupe_preserve_order(src_vessels + [dest_v])
                    writes_res = [dest_v]
                    active_vessel = dest_v
            elif op in ("transfer", "aspirate", "dispense") and any(
                e in STRICT_DERIVED_ENTITIES for e in consumed_ents
            ):
                # Phase transfer (e.g. "transfer the supernatant to Tube B")
                phase_ent = next(e for e in consumed_ents if e in STRICT_DERIVED_ENTITIES)
                dest_v = explicit_vs[0] if explicit_vs else _allocate_separate_vessel()
                src_res = phase_host_vessel.get(phase_ent, phase_ent)
                reads_res = [src_res]
                writes_res = [dest_v]
                phase_host_vessel[phase_ent] = dest_v
            elif op in ("transfer", "aspirate", "dispense") and len(explicit_vs) >= 2:
                m_from_to = re.search(
                    r"\bfrom\s+(?P<sk>Tube|Plate|Well|Column|Flask|Vial|Sample|Vessel)\s+(?P<sid>[A-Za-z0-9]{1,4})"
                    r".*?\b(?:to|into)\s+(?P<dk>Tube|Plate|Well|Column|Flask|Vial|Sample|Vessel)\s+(?P<did>[A-Za-z0-9]{1,4})\b",
                    txt,
                    re.IGNORECASE,
                )
                if m_from_to:
                    src_v = _canonical_vessel_name(m_from_to.group("sk"), m_from_to.group("sid"))
                    dst_v = _canonical_vessel_name(m_from_to.group("dk"), m_from_to.group("did"))
                else:
                    src_v, dst_v = explicit_vs[0], explicit_vs[-1]
                reads_res = [src_v, dst_v]
                writes_res = [dst_v]
                active_vessel = dst_v
            else:
                if explicit_vs:
                    target_v = explicit_vs[0]
                elif len(consumed_ents) == 1 and consumed_ents[0] in phase_host_vessel:
                    target_v = phase_host_vessel[consumed_ents[0]]
                else:
                    target_v = active_vessel
                reads_res = [target_v]
                writes_res = [target_v]
                if not _SEPARATE_TUBE_NEW_RE.search(txt):
                    active_vessel = target_v

            params, bioes_spans = ShorthandCanonicalizationRule.canonicalize_params_from_text(
                txt,
                tagger=self.tagger,
            )
            repeat_n = _detect_repeat_count(txt)

            created_ids: list[str] = []
            if repeat_n > 1 and self.unroll_repeats:
                for r_idx in range(1, repeat_n + 1):
                    nid = f"s{len(nodes)}"
                    rep_params = copy.deepcopy(params)
                    rep_params["repeat_index"] = r_idx
                    rep_params["repeat_total"] = repeat_n
                    node = ProtocolStepNode(
                        node_id=nid,
                        op=op,
                        raw_text=f"{txt} [repeat {r_idx}/{repeat_n}]",
                        reads_resources=reads_res,
                        writes_resources=writes_res,
                        produced_entities=produced_ents,
                        consumed_entities=consumed_ents,
                        params=rep_params,
                        bioes_spans=bioes_spans,
                    )
                    nodes.append(node)
                    created_ids.append(nid)
            else:
                nid = f"s{len(nodes)}"
                node_params = copy.deepcopy(params)
                if repeat_n > 1:
                    node_params["repeat_count"] = repeat_n
                node = ProtocolStepNode(
                    node_id=nid,
                    op=op,
                    raw_text=txt,
                    reads_resources=reads_res,
                    writes_resources=writes_res,
                    produced_entities=produced_ents,
                    consumed_entities=consumed_ents,
                    params=node_params,
                    bioes_spans=bioes_spans,
                )
                nodes.append(node)
                created_ids.append(nid)

            spec_to_node_ids[s_idx] = created_ids
            group_to_node_ids[sp.parallel_group].extend(created_ids)

            # Chain unrolled repetitions sequentially
            for i_rep in range(len(created_ids) - 1):
                edges.append(
                    DependencyEdge(
                        src=created_ids[i_rep],
                        dst=created_ids[i_rep + 1],
                        kind="WAW",
                        resource=writes_res[0] if writes_res else None,
                    )
                )

            # Register newly produced phases to their origin step and host vessel
            last_created = created_ids[-1]
            for pe in produced_ents:
                phase_origin_node[pe] = last_created
                if pe == "supernatant" and op in ("centrifuge", "spin", "pellet"):
                    if writes_res:
                        phase_host_vessel["pellet"] = writes_res[0]
                elif writes_res:
                    phase_host_vessel[pe] = writes_res[0]

            # Add PHASE_SPLIT edges from phase producers to first consumer of each derived entity
            first_created = created_ids[0]
            for ce in consumed_ents:
                if ce in STRICT_DERIVED_ENTITIES:
                    # Find most recent prior node producing `ce`
                    prod_candidates = [
                        prev_n.node_id
                        for prev_n in nodes
                        if prev_n.node_id not in created_ids
                        and ce in prev_n.produced_entities
                    ]
                    if prod_candidates:
                        edges.append(
                            DependencyEdge(
                                src=prod_candidates[-1],
                                dst=first_created,
                                kind="PHASE_SPLIT",
                                resource=ce,
                            )
                        )

            # Add explicit retroactive discourse edges
            if sp.retro_edge_from_idx is not None and sp.retro_edge_from_idx in spec_to_node_ids:
                ant_id = spec_to_node_ids[sp.retro_edge_from_idx][-1]
                edges.append(
                    DependencyEdge(
                        src=ant_id,
                        dst=first_created,
                        kind=sp.retro_edge_kind or "DISCOURSE_AFTER",
                        resource=reads_res[0] if reads_res else None,
                    )
                )

            # Add explicit sequential barrier edges ("then / next / finally") from immediately preceding group
            if sp.explicit_barrier_from_prev and sp.parallel_group > 0 and sp.retro_edge_from_idx is None:
                prev_grp_nodes = group_to_node_ids.get(sp.parallel_group - 1, [])
                for prev_nid in prev_grp_nodes:
                    edges.append(
                        DependencyEdge(
                            src=prev_nid,
                            dst=first_created,
                            kind="TEMPORAL",
                        )
                    )

        # Synthesize Bernstein RAW / WAR / WAW vessel-hazard edges following clause group order
        node_to_group: dict[str, int] = {}
        for grp_idx, nids in group_to_node_ids.items():
            for nid in nids:
                node_to_group[nid] = grp_idx

        last_writer: dict[str, str] = {}
        last_readers: dict[str, list[str]] = defaultdict(list)

        for node in nodes:
            nid = node.node_id
            for r in node.reads_resources:
                w_prev = last_writer.get(r)
                if w_prev and w_prev != nid:
                    edges.append(DependencyEdge(src=w_prev, dst=nid, kind="RAW", resource=r))
            for w in node.writes_resources:
                r_prevs = [x for x in last_readers.get(w, []) if x != nid]
                if r_prevs:
                    for rp in r_prevs:
                        edges.append(DependencyEdge(src=rp, dst=nid, kind="WAR", resource=w))
                elif w in last_writer and last_writer[w] != nid:
                    edges.append(
                        DependencyEdge(src=last_writer[w], dst=nid, kind="WAW", resource=w)
                    )

            for r in node.reads_resources:
                if nid not in last_readers[r]:
                    last_readers[r].append(nid)
            for w in node.writes_resources:
                last_writer[w] = nid
                last_readers[w] = [nid]

        # Deduplicate edges while preserving primary semantic edge kind per (src, dst)
        raw_dag = ProtocolDAG(
            protocol_id=protocol_id,
            nodes=nodes,
            edges=edges,
        )
        return raw_dag.transitive_reduction(preserve_temporal_bounds=True)

    def _apply_symbolic_cegar_repair(
        self,
        dag: ProtocolDAG,
        report: VerificationReport,
        discourse_constraints: Sequence[DiscourseOrderConstraint],
    ) -> ProtocolDAG:
        """Apply deterministic counterexample-guided graph repairs to a faulty candidate DAG."""
        nodes = [ProtocolStepNode.from_dict(n.to_dict()) for n in dag.nodes]
        edges = [DependencyEdge.from_dict(e.to_dict()) for e in dag.edges]
        node_map = {n.node_id: n for n in nodes}

        # 1. Canonicalize any uncanonicalized shorthands on nodes
        for n in nodes:
            new_params, new_spans = ShorthandCanonicalizationRule.canonicalize_params_from_text(
                n.raw_text,
                n.params,
                tagger=self.tagger,
            )
            n.params = new_params
            if not n.bioes_spans and new_spans:
                n.bioes_spans = new_spans
            # Ensure phase-producing ops declare their canonical derived entities
            for pe in PhaseSplitProvenanceRule.produced_phases_for_op(n.op, n.raw_text):
                if pe not in n.produced_entities:
                    n.produced_entities.append(pe)

        required_pairs: set[tuple[str, str, str, str | None]] = set()

        # 2. Repair retroactive discourse inversions and unordered entity provenance
        for v in report.violations:
            if v.code == "DISCOURSE_ORDER_INVERTED" and v.edge is not None:
                ant_id, con_id = v.edge
                kind = "DISCOURSE_AFTER"
                for dc in discourse_constraints:
                    m_a = _match_node_for_clause_key(nodes, dc.antecedent_key)
                    m_c = _match_node_for_clause_key(nodes, dc.consequent_key)
                    if m_a and m_c and m_a.node_id == ant_id and m_c.node_id == con_id:
                        kind = dc.edge_kind
                        break
                required_pairs.add((ant_id, con_id, kind, None))
            elif v.code == "ENTITY_PROVENANCE_UNORDERED" and v.edge is not None:
                prod_id, cons_id = v.edge
                shared_ent = None
                if prod_id in node_map and cons_id in node_map:
                    overlap = set(node_map[prod_id].produced_entities) & set(
                        node_map[cons_id].consumed_entities
                    )
                    if overlap:
                        shared_ent = min(overlap)
                required_pairs.add((prod_id, cons_id, "PHASE_SPLIT", shared_ent))

        if required_pairs:
            reverse_pairs = {(dst, src) for src, dst, _, _ in required_pairs}
            edges = [e for e in edges if (e.src, e.dst) not in reverse_pairs and e.src != e.dst]
            for src, dst, kind, res in sorted(required_pairs):
                if not any(e.src == src and e.dst == dst for e in edges):
                    edges.append(DependencyEdge(src=src, dst=dst, kind=kind, resource=res))

        # 3. Break any remaining spurious cycle edges and remove invalid/dangling edges
        valid_ids = {n.node_id for n in nodes}
        edges = [
            e
            for e in edges
            if e.src in valid_ids
            and e.dst in valid_ids
            and e.src != e.dst
            and e.kind in ALLOWED_DEPENDENCY_KINDS
        ]
        temp_dag = ProtocolDAG(protocol_id=dag.protocol_id, nodes=nodes, edges=edges)
        guard = 0
        while True:
            cyc = _find_cycle_witness(temp_dag)
            if cyc is None or guard > len(edges) + 2:
                break
            guard += 1
            req_uv = {(s, d) for s, d, _, _ in required_pairs}
            removed = False
            for idx_c in range(len(cyc) - 1, 0, -1):
                u_c, v_c = cyc[idx_c - 1], cyc[idx_c]
                if (u_c, v_c) not in req_uv:
                    edges = [e for e in edges if not (e.src == u_c and e.dst == v_c)]
                    removed = True
                    break
            if not removed and len(cyc) >= 2:
                u_c, v_c = cyc[-2], cyc[-1]
                edges = [e for e in edges if not (e.src == u_c and e.dst == v_c)]
            temp_dag = ProtocolDAG(protocol_id=dag.protocol_id, nodes=nodes, edges=edges)

        # 4. Repair unordered Bernstein RAW/WAR/WAW vessel races respecting topological rank
        reach = _compute_reachability(temp_dag)
        ranks = temp_dag.topological_rank
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                u, v = nodes[i], nodes[j]
                if (v.node_id in reach.get(u.node_id, set())) or (
                    u.node_id in reach.get(v.node_id, set())
                ):
                    continue
                w_u, r_u = set(u.writes_resources), set(u.reads_resources)
                w_v, r_v = set(v.writes_resources), set(v.reads_resources)
                conflict = (w_u & w_v) | (w_u & r_v) | (r_u & w_v)
                if not conflict:
                    continue
                res = min(conflict)
                first, second = (
                    (u, v) if ranks.get(u.node_id, i) <= ranks.get(v.node_id, j) else (v, u)
                )
                if res in set(first.writes_resources) & set(second.writes_resources):
                    hkind = "WAW"
                elif res in set(first.writes_resources) & set(second.reads_resources):
                    hkind = "RAW"
                else:
                    hkind = "WAR"
                edges.append(
                    DependencyEdge(src=first.node_id, dst=second.node_id, kind=hkind, resource=res)
                )
                temp_dag = ProtocolDAG(protocol_id=dag.protocol_id, nodes=nodes, edges=edges)
                reach = _compute_reachability(temp_dag)

        # Reconstruct fresh ProtocolDAG (recomputes valid topological_rank certificate & sha256)
        return ProtocolDAG(
            protocol_id=dag.protocol_id,
            nodes=nodes,
            edges=edges,
            preserve_explicit_ranks=False,
        )

    @staticmethod
    def _raise_if_non_repairable(report: VerificationReport) -> None:
        for v in report.violations:
            if v.code in ("VAGUE_PARAMETER", "UNGROUNDED_HALLUCINATED_NUMBER"):
                raise VagueParameterError(v.to_counterexample())
            if v.code == "ENTITY_PROVENANCE_ORPHAN":
                raise EntityProvenanceError(v.to_counterexample())

    def compile(
        self,
        prose: str,
        *,
        protocol_id: str = "protocol_001",
        initial_entities: Iterable[str] | None = None,
        require_derived_lysate: bool = False,
    ) -> ProtocolDAG:
        """Compile non-standard wet-lab prose into a formally verified ``ProtocolDAG``."""
        if not isinstance(prose, str) or not prose.strip():
            raise ProtocolCompilationError("Input protocol prose must be a non-empty string.")

        # Stage 0: Fail-closed vague-parameter pre-check on input prose
        vague_rule = VagueParameterRejectionRule()
        prose_vague = vague_rule.scan_text(prose)
        if prose_vague:
            raise VagueParameterError(prose_vague[0].to_counterexample())

        _, grounded_spans = ShorthandCanonicalizationRule.extract_bioes_and_quantities(
            prose, tagger=self.tagger
        )
        discourse_constraints = RetroactiveClauseOrderRule.extract_constraints(prose)

        feedback_history: list[list[str]] = []
        current_feedback: list[str] | None = None
        candidate_dag: ProtocolDAG | None = None
        last_report: VerificationReport | None = None

        total_attempts = 1 + self.max_repairs
        for attempt in range(total_attempts):
            if self.llm_backend.is_active:
                cand_dict = self.llm_backend.generate(
                    prose,
                    protocol_id=protocol_id,
                    grounded_spans=grounded_spans,
                    feedback=current_feedback,
                    attempt=attempt,
                )
                cand_dict.setdefault("protocol_id", protocol_id)
                preserve_ranks = "topological_rank" in cand_dict and bool(
                    cand_dict["topological_rank"]
                )
                candidate_dag = ProtocolDAG.from_dict(
                    cand_dict,
                    preserve_explicit_ranks=preserve_ranks,
                )
                # Populate BIOES spans on LLM-emitted nodes if omitted
                for n in candidate_dag.nodes:
                    if not n.bioes_spans and n.raw_text:
                        _, spans_n = ShorthandCanonicalizationRule.extract_bioes_and_quantities(
                            n.raw_text,
                            tagger=self.tagger,
                        )
                        n.bioes_spans = spans_n
                candidate_dag = ProtocolDAG(
                    protocol_id=candidate_dag.protocol_id,
                    nodes=candidate_dag.nodes,
                    edges=candidate_dag.edges,
                    topological_rank=candidate_dag.topological_rank,
                    preserve_explicit_ranks=preserve_ranks,
                )
            else:
                if attempt == 0 or candidate_dag is None:
                    candidate_dag = self._compile_offline_discourse_dag(
                        prose, protocol_id=protocol_id
                    )

            report = verify_prose_protocol_dag(
                candidate_dag,
                discourse_constraints=discourse_constraints,
                raw_prose=prose,
                initial_entities=initial_entities,
                require_derived_lysate=require_derived_lysate,
            )
            last_report = report

            if report.ok:
                self.last_trace = CompilationTrace(
                    attempts=attempt + 1,
                    repaired=attempt > 0,
                    feedback_history=feedback_history,
                    final_report=report,
                )
                return candidate_dag

            self._raise_if_non_repairable(report)

            current_feedback = report.counterexamples
            feedback_history.append(current_feedback)

            # When offline or on final CEGAR repair pass with symbolic fallback enabled,
            # apply deterministic counterexample-guided graph repair.
            if self.enable_symbolic_cegar and (
                not self.llm_backend.is_active or attempt == total_attempts - 1
            ):
                repaired_dag = self._apply_symbolic_cegar_repair(
                    candidate_dag,
                    report,
                    discourse_constraints,
                )
                repaired_report = verify_prose_protocol_dag(
                    repaired_dag,
                    discourse_constraints=discourse_constraints,
                    raw_prose=prose,
                    initial_entities=initial_entities,
                    require_derived_lysate=require_derived_lysate,
                )
                if repaired_report.ok:
                    self.last_trace = CompilationTrace(
                        attempts=attempt + 1,
                        repaired=True,
                        feedback_history=feedback_history,
                        final_report=repaired_report,
                    )
                    return repaired_dag
                candidate_dag = repaired_dag
                last_report = repaired_report
                self._raise_if_non_repairable(repaired_report)

        assert last_report is not None
        self.last_trace = CompilationTrace(
            attempts=total_attempts,
            repaired=False,
            feedback_history=feedback_history,
            final_report=last_report,
        )
        raise ProtocolVerificationError(
            f"ProtocolDAG failed formal verification after {self.max_repairs} CEGAR repair(s): "
            + "; ".join(last_report.counterexamples),
            report=last_report,
        )


def compile_prose_to_dag(
    prose: str,
    *,
    protocol_id: str = "protocol_001",
    llm_backend: LLMProseDAGBackend | Callable[..., Any] | None = None,
    tagger: LinearChainSpanTagger | None = None,
    max_repairs: int = 3,
    unroll_repeats: bool = True,
    enable_symbolic_cegar: bool = True,
    initial_entities: Iterable[str] | None = None,
    require_derived_lysate: bool = False,
) -> ProtocolDAG:
    """Convenience entry point compiling wet-lab prose into a verified ``ProtocolDAG``."""
    compiler = ProseProtocolDAGCompiler(
        llm_backend=llm_backend,
        tagger=tagger,
        max_repairs=max_repairs,
        unroll_repeats=unroll_repeats,
        enable_symbolic_cegar=enable_symbolic_cegar,
    )
    return compiler.compile(
        prose,
        protocol_id=protocol_id,
        initial_entities=initial_entities,
        require_derived_lysate=require_derived_lysate,
    )


# ---------------------------------------------------------------------------
# CLI Entry Point: python -m protocol.dag_compiler
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Compile wet-lab prose into a formally verified autolab-protocol-dag/v1 graph."
    )
    src_grp = ap.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--text", type=str, help="Inline wet-lab protocol prose string.")
    src_grp.add_argument("--input", type=Path, help="Path to plain-text wet-lab protocol file.")
    src_grp.add_argument(
        "--verify-json",
        type=Path,
        help="Path to an existing autolab-protocol-dag/v1 JSON file to verify formally.",
    )
    ap.add_argument("--protocol-id", type=str, default=None, help="Protocol identifier.")
    ap.add_argument(
        "--format",
        choices=("json", "mermaid", "dot"),
        default="json",
        help="Output serialization format (default: json).",
    )
    ap.add_argument("--out", type=Path, default=None, help="Optional file path to write output.")
    ap.add_argument(
        "--transitive-reduction",
        action="store_true",
        help="Apply transitive reduction before serializing the DAG.",
    )
    ap.add_argument(
        "--no-unroll-repeats",
        action="store_true",
        help="Keep structured repeat_count instead of unrolling Nx loops.",
    )
    ap.add_argument(
        "--provider",
        choices=("offline", "openai", "gemini", "anthropic"),
        default="offline",
        help="Prose-to-DAG backend provider (default: offline deterministic).",
    )
    ap.add_argument("--model", type=str, default=None, help="Optional LLM model identifier.")
    ap.add_argument("--max-repairs", type=int, default=3, help="Maximum CEGAR repair iterations.")
    ap.add_argument(
        "--tagger-bundle",
        type=Path,
        default=None,
        help="Optional fitted LinearChainSpanTagger .json.gz bundle path.",
    )

    args = ap.parse_args(argv)

    try:
        if args.verify_json is not None:
            raw_json = args.verify_json.read_text(encoding="utf-8")
            dag = ProtocolDAG.from_json(raw_json, preserve_explicit_ranks=True)
            report = verify_prose_protocol_dag(dag)
            rendered = json.dumps(report.to_dict(), indent=2)
            if args.out is not None:
                args.out.parent.mkdir(parents=True, exist_ok=True)
                args.out.write_text(rendered + "\n", encoding="utf-8")
            print(rendered)
            return 0 if report.ok else 1

        if args.input is not None:
            if not args.input.is_file():
                raise FileNotFoundError(f"Input protocol file does not exist: {args.input}")
            prose = args.input.read_text(encoding="utf-8")
            proto_id = args.protocol_id or args.input.stem
        else:
            prose = str(args.text)
            proto_id = args.protocol_id or "protocol_001"

        backend = LLMProseDAGBackend(provider=args.provider, model=args.model)
        compiler = ProseProtocolDAGCompiler(
            llm_backend=backend,
            tagger_bundle_path=args.tagger_bundle,
            max_repairs=args.max_repairs,
            unroll_repeats=not args.no_unroll_repeats,
        )
        dag = compiler.compile(prose, protocol_id=proto_id)
        if args.transitive_reduction:
            dag = dag.transitive_reduction()

        if args.format == "mermaid":
            rendered = dag.to_mermaid().rstrip("\n")
        elif args.format == "dot":
            rendered = dag.to_graphviz_dot().rstrip("\n")
        else:
            rendered = dag.to_json(indent=2)

        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except (FileNotFoundError, ProtocolCompilationError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
