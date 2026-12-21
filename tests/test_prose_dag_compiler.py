"""Comprehensive offline unit tests for `protocol/dag_compiler.py`."""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from protocol.dag_compiler import (
    PROTOCOL_DAG_SCHEMA_VERSION,
    DependencyEdge,
    EntityProvenanceError,
    LLMProseDAGBackend,
    ProseProtocolDAGCompiler,
    ProtocolDAG,
    ProtocolStepNode,
    ProtocolVerificationError,
    VagueParameterError,
    compile_prose_to_dag,
    verify_prose_protocol_dag,
)
from protocol.dag_compiler import (
    main as dag_cli_main,
)
from protocol.learned_tagger import LinearChainSpanTagger, save_tagger_bundle

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Retroactive Temporal Clauses (Natural-Language vs. Execution Order)
# ---------------------------------------------------------------------------


def test_retroactive_after_clause_inverts_centrifuge_and_incubate() -> None:
    prose = "Centrifuge the lysate at 12000xg for 10 min after incubating on ice for 15 min."
    dag = compile_prose_to_dag(prose, protocol_id="retro_after")

    assert dag.schema_version == PROTOCOL_DAG_SCHEMA_VERSION
    assert len(dag.nodes) == 2
    ops_in_topo = [ {n.node_id: n for n in dag.nodes}[nid].op for nid in dag.topological_order ]
    assert ops_in_topo == ["incubate", "centrifuge"]

    inc_node = dag.nodes[0]
    cent_node = dag.nodes[1]
    assert inc_node.op == "incubate"
    assert inc_node.params["temp_c"] == pytest.approx(4.0)
    assert inc_node.params["duration_s"] == pytest.approx(900.0)
    assert cent_node.op == "centrifuge"
    assert cent_node.params["speed_rcf"] == pytest.approx(12000.0)
    assert cent_node.params["duration_s"] == pytest.approx(600.0)
    assert set(cent_node.produced_entities) >= {"supernatant", "pellet"}

    assert any(
        e.src == inc_node.node_id
        and e.dst == cent_node.node_id
        and e.kind == "DISCOURSE_AFTER"
        for e in dag.edges
    )
    assert dag.critical_path_s == pytest.approx(1500.0)
    assert verify_prose_protocol_dag(dag).ok


def test_retroactive_prior_to_clause_orders_heat_before_add() -> None:
    prose = "Prior to adding 10 uL proteinase K to Tube A, heat Tube A at 65 C for 10 min."
    dag = compile_prose_to_dag(prose, protocol_id="retro_prior_to")

    assert len(dag.nodes) == 2
    by_id = {n.node_id: n for n in dag.nodes}
    ordered_ops = [by_id[nid].op for nid in dag.topological_order]
    assert ordered_ops == ["heat", "add"]

    heat_node = by_id[dag.topological_order[0]]
    add_node = by_id[dag.topological_order[1]]
    assert heat_node.params["temp_c"] == pytest.approx(65.0)
    assert heat_node.params["duration_s"] == pytest.approx(600.0)
    assert add_node.params["volume_ul"] == pytest.approx(10.0)
    assert add_node.params["volume_nl"] == 10000
    assert heat_node.writes_resources == ["Tube_A"]
    assert add_node.writes_resources == ["Tube_A"]
    assert any(
        e.src == heat_node.node_id
        and e.dst == add_node.node_id
        and e.kind == "DISCOURSE_BEFORE"
        for e in dag.edges
    )


def test_retroactive_once_passive_clause_orders_spin_before_add() -> None:
    prose = "Add 50 uL elution buffer once the column has been spun dry for 2 min."
    dag = compile_prose_to_dag(prose, protocol_id="retro_once_column")

    by_id = {n.node_id: n for n in dag.nodes}
    ordered_ops = [by_id[nid].op for nid in dag.topological_order]
    assert ordered_ops == ["spin", "add"]

    spin_node = by_id[dag.topological_order[0]]
    add_node = by_id[dag.topological_order[1]]
    assert spin_node.params["duration_s"] == pytest.approx(120.0)
    assert "Column_1" in spin_node.writes_resources
    assert "Column_1" in add_node.writes_resources
    assert add_node.params["volume_ul"] == pytest.approx(50.0)
    assert add_node.params["volume_nl"] == 50000
    assert "flow-through" in spin_node.produced_entities


def test_fronted_after_and_mid_before_clauses() -> None:
    dag_a = compile_prose_to_dag(
        "After incubating Tube A at 37 C for 20 min, vortex Tube A at 1500 rpm for 15 s."
    )
    by_a = {n.node_id: n for n in dag_a.nodes}
    assert [by_a[i].op for i in dag_a.topological_order] == ["incubate", "vortex"]

    dag_b = compile_prose_to_dag(
        "Chill Tube B on ice for 5 min before dispensing 100 uL ethanol into Tube B."
    )
    by_b = {n.node_id: n for n in dag_b.nodes}
    assert [by_b[i].op for i in dag_b.topological_order] == ["cool", "dispense"]


# ---------------------------------------------------------------------------
# 2. Implicit Coreference, Phase-Split Parallel Branches & Join
# ---------------------------------------------------------------------------


def test_centrifuge_phase_split_creates_parallel_depth_layer_and_join() -> None:
    prose = (
        "Pellet cells at 4000xg for 5 min; "
        "transfer the supernatant to Tube B while resuspending the pellet in 200 uL lysis buffer; "
        "then combine Tube B into Tube A."
    )
    dag = compile_prose_to_dag(prose, protocol_id="phase_split_join")
    report = verify_prose_protocol_dag(dag)
    assert report.ok

    assert len(dag.nodes) == 4
    assert len(dag.depth_layers) == 3
    assert len(dag.depth_layers[0]) == 1
    assert len(dag.depth_layers[1]) == 2  # Parallel supernatant/Tube_B & pellet/Tube_A branches!
    assert len(dag.depth_layers[2]) == 1

    by_id = {n.node_id: n for n in dag.nodes}
    cent = by_id[dag.depth_layers[0][0]]
    assert cent.op == "centrifuge"
    assert set(cent.produced_entities) == {"supernatant", "pellet"}

    branch_ops = {by_id[nid].op: by_id[nid] for nid in dag.depth_layers[1]}
    assert set(branch_ops) == {"transfer", "resuspend"}
    assert branch_ops["transfer"].writes_resources == ["Tube_B"]
    assert branch_ops["transfer"].consumed_entities == ["supernatant"]
    assert branch_ops["resuspend"].writes_resources == ["Tube_A"]
    assert branch_ops["resuspend"].consumed_entities == ["pellet"]
    assert branch_ops["resuspend"].params["volume_nl"] == 200000

    join_node = by_id[dag.depth_layers[2][0]]
    assert join_node.op == "combine"
    assert set(join_node.reads_resources) >= {"Tube_A", "Tube_B"}

    # Verify PHASE_SPLIT edges from centrifuge to both branches and zero edge between branches
    phase_edges = [e for e in dag.edges if e.src == cent.node_id and e.kind == "PHASE_SPLIT"]
    assert len(phase_edges) == 2
    branch_ids = set(dag.depth_layers[1])
    assert not any(e.src in branch_ids and e.dst in branch_ids for e in dag.edges)


def test_meanwhile_and_separate_tube_parallel_branches_reduce_critical_path() -> None:
    prose = (
        "Incubate Tube A at 37 C for 20 min; "
        "meanwhile, in a separate tube, mix 50 uL enzyme at RT for 5 min; "
        "then transfer the separate tube to Tube A."
    )
    dag = compile_prose_to_dag(prose, protocol_id="meanwhile_parallel")
    assert verify_prose_protocol_dag(dag).ok

    assert len(dag.depth_layers) == 2
    assert len(dag.depth_layers[0]) == 2
    # Parallel critical path is max(1200s, 300s) = 1200s < sequential 1500s
    assert dag.critical_path_s == pytest.approx(1200.0)

    by_id = {n.node_id: n for n in dag.nodes}
    sep_mix = next(n for n in dag.nodes if n.op == "mix")
    assert sep_mix.writes_resources == ["Tube_B"]
    join_transfer = by_id[dag.depth_layers[1][0]]
    assert set(join_transfer.reads_resources) == {"Tube_B", "Tube_A"}
    assert join_transfer.writes_resources == ["Tube_A"]


def test_in_parallel_independent_vessels_compile_into_single_wavefront() -> None:
    prose = "Heat Tube A at 95 C for 5 min; in parallel, chill Tube B on ice for 5 min."
    dag = compile_prose_to_dag(prose)
    assert dag.edges == []
    assert len(dag.depth_layers) == 1
    assert len(dag.depth_layers[0]) == 2
    assert dag.critical_path_s == pytest.approx(300.0)


# ---------------------------------------------------------------------------
# 3. Loop Unrolling & Structured Repeat Expansion (`3x wash`)
# ---------------------------------------------------------------------------


def test_wash_pellet_3x_loop_unrolling_and_structured_mode() -> None:
    prose = "Pellet cells at 4000xg for 5 min; wash the pellet 3x with 500 uL cold PBS."
    dag_unrolled = compile_prose_to_dag(prose, unroll_repeats=True)
    assert verify_prose_protocol_dag(dag_unrolled).ok

    wash_nodes = [n for n in dag_unrolled.nodes if n.op == "wash"]
    assert len(wash_nodes) == 3
    assert [n.params["repeat_index"] for n in wash_nodes] == [1, 2, 3]
    for wn in wash_nodes:
        assert wn.params["repeat_total"] == 3
        assert wn.params["volume_ul"] == pytest.approx(500.0)
        assert wn.params["volume_nl"] == 500000
        assert wn.params["temp_c"] == pytest.approx(4.0)
        assert "pellet" in wn.consumed_entities

    # Structured non-unrolled option
    dag_struct = compile_prose_to_dag(prose, unroll_repeats=False)
    assert verify_prose_protocol_dag(dag_struct).ok
    assert len([n for n in dag_struct.nodes if n.op == "wash"]) == 1
    assert dag_struct.nodes[1].params["repeat_count"] == 3


def test_10x_buffer_stock_is_not_misclassified_as_repeat_loop() -> None:
    prose = "Add 50 uL of 10X PBS buffer to Tube A and incubate at RT for 5 min."
    dag = compile_prose_to_dag(prose)
    assert len(dag.nodes) == 2
    add_node = dag.nodes[0]
    assert "repeat_index" not in add_node.params
    assert add_node.params["concentration"] is not None
    assert add_node.params["concentration"]["unit"] == "X"


# ---------------------------------------------------------------------------
# 4. Shorthand Canonicalization & BIOES Tagger Integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("prose", "expected_temp_c", "expected_dur_s", "expected_vol_ul", "expected_vol_nl"),
    [
        ("Incubate Tube A at RT for 10 min with 50 µL buffer.", 25.0, 600.0, 50.0, 50000),
        ("Incubate Tube A at room temperature O/N with 0.05 mL buffer.", 25.0, 43200.0, 50.0, 50000),
        ("Chill Tube A in an ice-bath for 30 min with 250 nL enzyme.", 4.0, 1800.0, 0.25, 250),
        ("Incubate Sample A on dry ice overnight.", -78.0, 43200.0, None, None),
    ],
)
def test_shorthand_canonicalization_across_temp_time_and_nanoliters(
    prose: str,
    expected_temp_c: float,
    expected_dur_s: float,
    expected_vol_ul: float | None,
    expected_vol_nl: int | None,
) -> None:
    dag = compile_prose_to_dag(prose)
    assert len(dag.nodes) == 1
    p = dag.nodes[0].params
    assert p["temp_c"] == pytest.approx(expected_temp_c)
    assert p["duration_s"] == pytest.approx(expected_dur_s)
    if expected_vol_ul is None:
        assert p["volume_ul"] is None
        assert p["volume_nl"] is None
    else:
        assert p["volume_ul"] == pytest.approx(expected_vol_ul)
        assert p["volume_nl"] == expected_vol_nl
        assert isinstance(p["volume_nl"], int)


def test_rt_pcr_is_not_misread_as_room_temperature_shorthand() -> None:
    prose = "Prepare RT-PCR reaction with 20 uL master mix in Tube A at 50 C for 15 min."
    dag = compile_prose_to_dag(prose)
    assert dag.nodes[0].params["temp_c"] == pytest.approx(50.0)


def test_linear_chain_span_tagger_bundle_integration(tmp_path: Path) -> None:
    train_docs = [
        (
            "d0",
            "Add 100 uL buffer and incubate at 37 C for 10 min.",
            {("Amount", 4, 10), ("Temperature", 34, 38), ("Time", 43, 49)},
        ),
        (
            "d1",
            "Centrifuge at 12000xg for 5 min.",
            {("Speed", 14, 21), ("Time", 26, 31)},
        ),
    ]
    tagger = LinearChainSpanTagger(epochs=8).fit_documents(train_docs)
    bundle_path = save_tagger_bundle(tmp_path / "mini_tagger.json.gz", tagger)

    compiler = ProseProtocolDAGCompiler(tagger_bundle_path=bundle_path)
    dag = compiler.compile("Add 100 uL buffer to Tube A; centrifuge at 12000xg for 5 min.")
    assert len(dag.nodes) == 2
    assert dag.nodes[0].bioes_spans
    assert any(
        tok["bioes"].endswith("Amount")
        for sp in dag.nodes[0].bioes_spans
        for tok in sp["tokens"]
    )


# ---------------------------------------------------------------------------
# 5. Vague-Parameter Fail-Closed Rejection & Anti-Hallucination
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "vague_prose",
    [
        "Add some buffer to Tube A and mix.",
        "Dispense a splash of ethanol into Tube B.",
        "Incubate Tube A briefly at 37 C.",
        "Spin Tube A at 4000xg for a while.",
        "Vortex Tube A gently for a few seconds.",
        "Add lysis buffer to Tube A.",
    ],
)
def test_vague_parameter_prose_fails_closed_without_hallucination(vague_prose: str) -> None:
    with pytest.raises(VagueParameterError):
        compile_prose_to_dag(vague_prose)


def test_verifier_rejects_ungrounded_llm_hallucinated_numbers() -> None:
    hallucinated_node = ProtocolStepNode(
        node_id="s0",
        op="incubate",
        raw_text="Incubate sample at RT.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"temp_c": 25.0, "duration_s": 600.0},  # 600 s has NO span in raw_text!
    )
    dag = ProtocolDAG(protocol_id="hallucinated", nodes=[hallucinated_node], edges=[])
    report = verify_prose_protocol_dag(dag)
    assert not report.ok
    assert any(v.code == "UNGROUNDED_HALLUCINATED_NUMBER" for v in report.violations)


# ---------------------------------------------------------------------------
# 6. Derived-Phase Entity Provenance Continuity & Orphan Rejection
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "orphan_prose",
    [
        "Aspirate 100 uL of the supernatant into Tube B.",
        "Resuspend the pellet in 200 uL PBS.",
        "Transfer 50 uL of the filtrate into Tube B.",
        "Collect 40 uL of the eluate in Tube B.",
        "Discard the flow-through from Column 1.",
    ],
)
def test_orphan_derived_phase_entities_are_formally_rejected(orphan_prose: str) -> None:
    with pytest.raises(EntityProvenanceError):
        compile_prose_to_dag(orphan_prose)


def test_filter_elute_and_lyse_phase_provenance_chains_verify() -> None:
    prose = (
        "Lyse cells in Tube A with 200 uL buffer for 5 min; "
        "filter the lysate in Tube A for 2 min; "
        "transfer 150 uL of the filtrate to Column 1; "
        "elute from Column 1 with 50 uL buffer for 1 min; "
        "transfer 45 uL of the eluate to Tube B."
    )
    dag = compile_prose_to_dag(prose)
    report = verify_prose_protocol_dag(dag)
    assert report.ok
    assert len(dag.nodes) == 5


def test_marked_derived_lysate_without_producer_is_rejected() -> None:
    node = ProtocolStepNode(
        node_id="s0",
        op="centrifuge",
        raw_text="Centrifuge the lysate at 12000xg for 10 min.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        consumed_entities=["derived:lysate"],
        produced_entities=["supernatant", "pellet"],
        params={"speed_rcf": 12000.0, "duration_s": 600.0},
    )
    dag = ProtocolDAG(protocol_id="marked_lysate", nodes=[node], edges=[])
    report = verify_prose_protocol_dag(dag)
    assert not report.ok
    assert not report.provenance_ok
    assert any(v.code == "ENTITY_PROVENANCE_ORPHAN" for v in report.violations)


# ---------------------------------------------------------------------------
# 7. Formal Verifier: Cycles, Ranks, Bernstein Hazards, Confluence & STN
# ---------------------------------------------------------------------------


def test_formal_verifier_rejects_directed_cycle_and_bad_rank_witness() -> None:
    n0 = ProtocolStepNode(
        node_id="s0",
        op="heat",
        raw_text="Heat Tube A at 65 C for 5 min.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"temp_c": 65.0, "duration_s": 300.0},
        topological_rank=0,
    )
    n1 = ProtocolStepNode(
        node_id="s1",
        op="cool",
        raw_text="Cool Tube A on ice for 5 min.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"temp_c": 4.0, "duration_s": 300.0},
        topological_rank=1,
    )
    cyclic_dag = ProtocolDAG(
        protocol_id="cyclic",
        nodes=[n0, n1],
        edges=[
            DependencyEdge(src="s0", dst="s1", kind="RAW", resource="Tube_A"),
            DependencyEdge(src="s1", dst="s0", kind="RAW", resource="Tube_A"),
        ],
        topological_rank={"s0": 0, "s1": 1},
        preserve_explicit_ranks=True,
    )
    report = verify_prose_protocol_dag(cyclic_dag)
    assert not report.ok
    assert not report.topological_witness_ok
    codes = {v.code for v in report.violations}
    assert "TOPOLOGICAL_CYCLE" in codes
    assert "INVALID_TOPOLOGICAL_RANK" in codes


def test_formal_verifier_rejects_tampered_rank_witness_even_on_acyclic_graph() -> None:
    n0 = ProtocolStepNode(
        node_id="s0",
        op="heat",
        raw_text="Heat Tube A at 65 C for 5 min.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"temp_c": 65.0, "duration_s": 300.0},
        topological_rank=5,
    )
    n1 = ProtocolStepNode(
        node_id="s1",
        op="cool",
        raw_text="Cool Tube A on ice for 5 min.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"temp_c": 4.0, "duration_s": 300.0},
        topological_rank=2,
    )
    bad_rank_dag = ProtocolDAG(
        protocol_id="bad_ranks",
        nodes=[n0, n1],
        edges=[DependencyEdge(src="s0", dst="s1", kind="RAW", resource="Tube_A")],
        topological_rank={"s0": 5, "s1": 2},
        preserve_explicit_ranks=True,
    )
    report = verify_prose_protocol_dag(bad_rank_dag)
    assert not report.ok
    assert any(v.code == "INVALID_TOPOLOGICAL_RANK" for v in report.violations)


def test_formal_verifier_catches_unordered_bernstein_vessel_race_and_non_confluence() -> None:
    n0 = ProtocolStepNode(
        node_id="s0",
        op="add",
        raw_text="Add 50 uL buffer to Tube A.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"volume_ul": 50.0, "volume_nl": 50000},
    )
    n1 = ProtocolStepNode(
        node_id="s1",
        op="heat",
        raw_text="Heat Tube A at 95 C for 5 min.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"temp_c": 95.0, "duration_s": 300.0},
    )
    # Missing edge between s0 and s1 despite conflicting writes to Tube_A!
    racy_dag = ProtocolDAG(protocol_id="racy", nodes=[n0, n1], edges=[])
    report = verify_prose_protocol_dag(racy_dag)
    assert not report.ok
    assert not report.bernstein_confluence_ok
    codes = {v.code for v in report.violations}
    assert "BERNSTEIN_HAZARD_RACE" in codes
    assert "NON_CONFLUENT_LINEARIZATIONS" in codes


def test_formal_verifier_allows_concurrent_pure_reads_of_shared_stock_reagent() -> None:
    n0 = ProtocolStepNode(
        node_id="s0",
        op="transfer",
        raw_text="Transfer 50 uL stock to Tube A.",
        reads_resources=["Stock_PBS"],
        writes_resources=["Tube_A"],
        params={"volume_ul": 50.0, "volume_nl": 50000},
    )
    n1 = ProtocolStepNode(
        node_id="s1",
        op="transfer",
        raw_text="Transfer 50 uL stock to Tube B.",
        reads_resources=["Stock_PBS"],
        writes_resources=["Tube_B"],
        params={"volume_ul": 50.0, "volume_nl": 50000},
    )
    rar_dag = ProtocolDAG(protocol_id="rar_safe", nodes=[n0, n1], edges=[])
    report = verify_prose_protocol_dag(rar_dag)
    assert report.ok
    assert report.bernstein_confluence_ok


def test_formal_verifier_rejects_negative_params_and_below_absolute_zero() -> None:
    n_bad = ProtocolStepNode(
        node_id="s0",
        op="incubate",
        raw_text="Incubate at -300 C for 10 min.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"temp_c": -300.0, "duration_s": -5.0, "volume_ul": -10.0, "volume_nl": -10000},
    )
    dag = ProtocolDAG(protocol_id="bad_phys", nodes=[n_bad], edges=[])
    report = verify_prose_protocol_dag(dag)
    assert not report.ok
    assert not report.physical_params_ok
    codes = {v.code for v in report.violations}
    assert "BELOW_ABSOLUTE_ZERO" in codes
    assert "NEGATIVE_OR_NONFINITE_PARAMETER" in codes


def test_bellman_ford_stn_rejects_infeasible_max_lag_and_schedules_jit_feasible_dag() -> None:
    s0 = ProtocolStepNode(
        node_id="s0",
        op="heat",
        raw_text="Heat Tube A at 65 C for 1 min.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"temp_c": 65.0, "duration_s": 60.0},
    )
    s1 = ProtocolStepNode(
        node_id="s1",
        op="incubate",
        raw_text="Incubate Tube B at 37 C for 10 min.",
        reads_resources=["Tube_B"],
        writes_resources=["Tube_B"],
        params={"temp_c": 37.0, "duration_s": 600.0},
    )
    s2 = ProtocolStepNode(
        node_id="s2",
        op="combine",
        raw_text="Combine Tube A and Tube B.",
        reads_resources=["Tube_A", "Tube_B"],
        writes_resources=["Tube_A"],
    )

    # Case 1: Feasible JIT schedule — s0 (60s) must finish within max_lag_s=30s of s2 starting,
    # while s2 waits for s1 (600s). Bellman-Ford delays s0 to t >= 510s!
    jit_dag = ProtocolDAG(
        protocol_id="stn_jit_ok",
        nodes=[s0, s1, s2],
        edges=[
            DependencyEdge(src="s0", dst="s2", kind="RAW", resource="Tube_A", min_lag_s=0.0, max_lag_s=30.0),
            DependencyEdge(src="s1", dst="s2", kind="RAW", resource="Tube_B", min_lag_s=0.0),
        ],
    )
    rep_ok = verify_prose_protocol_dag(jit_dag)
    assert rep_ok.ok
    assert rep_ok.temporal_feasibility_ok
    assert rep_ok.earliest_start_s["s1"] == pytest.approx(0.0)
    assert rep_ok.earliest_start_s["s2"] == pytest.approx(600.0)
    assert rep_ok.earliest_start_s["s0"] == pytest.approx(510.0)

    # Case 2: Infeasible STN — s0 precedes s1 (600s) which precedes s2, AND s0 -> s2 has max_lag_s=120s!
    infeasible_dag = ProtocolDAG(
        protocol_id="stn_infeasible",
        nodes=[
            s0,
            ProtocolStepNode(
                node_id="s1",
                op="incubate",
                raw_text="Incubate Tube A at 37 C for 10 min.",
                reads_resources=["Tube_A"],
                writes_resources=["Tube_A"],
                params={"temp_c": 37.0, "duration_s": 600.0},
            ),
            ProtocolStepNode(
                node_id="s2",
                op="vortex",
                raw_text="Vortex Tube A for 10 s.",
                reads_resources=["Tube_A"],
                writes_resources=["Tube_A"],
                params={"duration_s": 10.0},
            ),
        ],
        edges=[
            DependencyEdge(src="s0", dst="s1", kind="RAW", resource="Tube_A", min_lag_s=0.0),
            DependencyEdge(src="s1", dst="s2", kind="RAW", resource="Tube_A", min_lag_s=0.0),
            DependencyEdge(src="s0", dst="s2", kind="TEMPORAL", min_lag_s=0.0, max_lag_s=120.0),
        ],
    )
    rep_bad = verify_prose_protocol_dag(infeasible_dag)
    assert not rep_bad.ok
    assert not rep_bad.temporal_feasibility_ok
    assert any(v.code == "TEMPORAL_DEADLINE_INFEASIBLE" for v in rep_bad.violations)


# ---------------------------------------------------------------------------
# 8. CEGAR Self-Repair Loop & LLMProseDAGBackend Adapters
# ---------------------------------------------------------------------------


def test_cegar_loop_feeds_counterexamples_to_mock_llm_and_repairs_inverted_dag() -> None:
    prose = "Centrifuge the lysate at 12000xg for 10 min after incubating on ice for 15 min."
    observed_calls: list[tuple[int, list[str]]] = []

    def faulty_then_repairing_llm(
        prompt_prose: str,
        feedback: list[str],
        attempt: int,
    ) -> dict[str, Any]:
        observed_calls.append((attempt, list(feedback)))
        n_cent = {
            "node_id": "n_cent",
            "op": "centrifuge",
            "raw_text": "Centrifuge the lysate at 12000xg for 10 min",
            "reads_resources": ["Tube_A"],
            "writes_resources": ["Tube_A"],
            "produced_entities": ["supernatant", "pellet"],
            "consumed_entities": ["lysate"],
            "params": {"speed_rcf": 12000.0, "duration_s": 600.0},
        }
        n_inc = {
            "node_id": "n_inc",
            "op": "incubate",
            "raw_text": "incubating on ice for 15 min",
            "reads_resources": ["Tube_A"],
            "writes_resources": ["Tube_A"],
            "produced_entities": [],
            "consumed_entities": [],
            "params": {"temp_c": 4.0, "duration_s": 900.0},
        }
        if attempt == 0:
            # Fault 1: surface-order edge n_cent -> n_inc violating 'after' retroactive clause!
            return {
                "protocol_id": "cegar_mock",
                "nodes": [n_cent, n_inc],
                "edges": [{"src": "n_cent", "dst": "n_inc", "kind": "TEMPORAL"}],
            }
        # Attempt 1 inspects verifier counterexample and flips edge to n_inc -> n_cent
        assert any("DISCOURSE_ORDER_INVERTED" in msg for msg in feedback)
        return {
            "protocol_id": "cegar_mock",
            "nodes": [n_inc, n_cent],
            "edges": [{"src": "n_inc", "dst": "n_cent", "kind": "DISCOURSE_AFTER", "resource": "Tube_A"}],
        }

    compiler = ProseProtocolDAGCompiler(
        llm_backend=faulty_then_repairing_llm,
        max_repairs=3,
        enable_symbolic_cegar=False,
    )
    dag = compiler.compile(prose, protocol_id="cegar_mock")
    assert len(observed_calls) == 2
    assert observed_calls[0][1] == []
    assert len(observed_calls[1][1]) >= 1
    assert compiler.last_trace is not None
    assert compiler.last_trace.repaired is True
    assert compiler.last_trace.attempts == 2
    assert dag.topological_order == ["n_inc", "n_cent"]


def test_symbolic_cegar_repairs_inverted_entity_provenance_and_bernstein_hazards() -> None:
    prose = "Pellet cells at 4000xg for 5 min; resuspend the pellet in 200 uL PBS."

    def stubborn_inverted_llm(
        _prose: str,
        _feedback: list[str],
        _attempt: int,
    ) -> dict[str, Any]:
        # Stubbornly emits resuspend BEFORE centrifuge with reversed edge!
        return {
            "protocol_id": "stubborn_inv",
            "nodes": [
                {
                    "node_id": "s_resus",
                    "op": "resuspend",
                    "raw_text": "resuspend the pellet in 200 uL PBS",
                    "reads_resources": ["Tube_A"],
                    "writes_resources": ["Tube_A"],
                    "produced_entities": [],
                    "consumed_entities": ["pellet"],
                    "params": {"volume_ul": 200.0, "volume_nl": 200000},
                },
                {
                    "node_id": "s_cent",
                    "op": "centrifuge",
                    "raw_text": "Pellet cells at 4000xg for 5 min",
                    "reads_resources": ["Tube_A"],
                    "writes_resources": ["Tube_A"],
                    "produced_entities": ["supernatant", "pellet"],
                    "consumed_entities": [],
                    "params": {"speed_rcf": 4000.0, "duration_s": 300.0},
                },
            ],
            "edges": [{"src": "s_resus", "dst": "s_cent", "kind": "RAW", "resource": "Tube_A"}],
        }

    compiler = ProseProtocolDAGCompiler(
        llm_backend=stubborn_inverted_llm,
        max_repairs=2,
        enable_symbolic_cegar=True,
    )
    repaired_dag = compiler.compile(prose, protocol_id="stubborn_inv")
    assert verify_prose_protocol_dag(repaired_dag).ok
    assert repaired_dag.topological_order == ["s_cent", "s_resus"]


def test_cegar_exhaustion_raises_protocol_verification_error_when_unrepairable() -> None:
    prose = "Heat Tube A at 65 C for 5 min."

    def unrepairable_llm(_prose: str, _feedback: list[str], _attempt: int) -> dict[str, Any]:
        return {
            "protocol_id": "unrepairable",
            "nodes": [
                {
                    "node_id": "s0",
                    "op": "heat",
                    "raw_text": "Heat Tube A at 65 C for 5 min.",
                    "reads_resources": ["Tube_A"],
                    "writes_resources": ["Tube_A"],
                    "produced_entities": [],
                    "consumed_entities": [],
                    "params": {"temp_c": -500.0, "duration_s": 300.0},
                }
            ],
            "edges": [],
        }

    compiler = ProseProtocolDAGCompiler(llm_backend=unrepairable_llm, max_repairs=2)
    with pytest.raises(ProtocolVerificationError) as exc_info:
        compiler.compile(prose)
    assert exc_info.value.report is not None
    assert not exc_info.value.report.ok


def test_llm_backend_builds_valid_stdlib_https_requests_for_openai_gemini_anthropic() -> None:
    prompt = "Protocol ID: p1\nWet-Lab Prose:\nHeat Tube A at 65 C for 5 min."

    openai_be = LLMProseDAGBackend(provider="openai", api_key="sk-test-openai")
    req_oa = openai_be.build_http_request(prompt)
    assert req_oa.full_url == "https://api.openai.com/v1/chat/completions"
    assert req_oa.get_header("Authorization") == "Bearer sk-test-openai"
    oa_body = json.loads(req_oa.data.decode("utf-8"))  # type: ignore[union-attr]
    assert oa_body["response_format"]["type"] == "json_schema"

    gemini_be = LLMProseDAGBackend(provider="gemini", api_key="gem-test-key")
    req_gm = gemini_be.build_http_request(prompt)
    assert "generativelanguage.googleapis.com" in req_gm.full_url
    assert req_gm.get_header("X-goog-api-key") == "gem-test-key"
    gm_body = json.loads(req_gm.data.decode("utf-8"))  # type: ignore[union-attr]
    assert gm_body["generationConfig"]["responseMimeType"] == "application/json"

    anth_be = LLMProseDAGBackend(provider="anthropic", api_key="anth-test-key")
    req_an = anth_be.build_http_request(prompt)
    assert req_an.full_url == "https://api.anthropic.com/v1/messages"
    assert req_an.get_header("X-api-key") == "anth-test-key"
    an_body = json.loads(req_an.data.decode("utf-8"))  # type: ignore[union-attr]
    assert an_body["tool_choice"] == {"type": "tool", "name": "emit_protocol_dag"}


# ---------------------------------------------------------------------------
# 9. Exporters, Transitive Reduction, SHA-256 & CLI
# ---------------------------------------------------------------------------


def test_exporters_json_roundtrip_mermaid_dot_and_transitive_reduction() -> None:
    prose = (
        "Pellet cells at 4000xg for 5 min; "
        "transfer the supernatant to Tube B while resuspending the pellet in 200 uL lysis buffer."
    )
    dag = compile_prose_to_dag(prose, protocol_id="export_demo")

    # JSON round-trip preserves exact SHA-256
    reloaded = ProtocolDAG.from_json(dag.to_json())
    assert reloaded.dag_sha256 == dag.dag_sha256
    assert reloaded.depth_layers == dag.depth_layers

    mermaid = dag.to_mermaid()
    assert mermaid.startswith("flowchart TD\n")
    assert "PHASE_SPLIT: supernatant" in mermaid
    assert "PHASE_SPLIT: pellet" in mermaid

    dot = dag.to_graphviz_dot()
    assert dot.startswith("digraph export_demo {")
    assert '"s0" -> "s1"' in dot

    # Add redundant transitive edge s0 -> s2 across chain s0 -> s1 -> s2 and verify reduction
    c0 = ProtocolStepNode("c0", "add", "Add 10 uL buffer to Tube A", ["Tube_A"], ["Tube_A"], params={"volume_ul": 10.0, "volume_nl": 10000})
    c1 = ProtocolStepNode("c1", "heat", "Heat Tube A at 65 C for 5 min", ["Tube_A"], ["Tube_A"], params={"temp_c": 65.0, "duration_s": 300.0})
    c2 = ProtocolStepNode("c2", "cool", "Cool Tube A on ice for 5 min", ["Tube_A"], ["Tube_A"], params={"temp_c": 4.0, "duration_s": 300.0})
    dense_dag = ProtocolDAG(
        protocol_id="dense",
        nodes=[c0, c1, c2],
        edges=[
            DependencyEdge("c0", "c1", "RAW", "Tube_A"),
            DependencyEdge("c1", "c2", "RAW", "Tube_A"),
            DependencyEdge("c0", "c2", "TEMPORAL", "Tube_A"),
        ],
    )
    reduced = dense_dag.transitive_reduction()
    assert {(e.src, e.dst) for e in reduced.edges} == {("c0", "c1"), ("c1", "c2")}
    assert verify_prose_protocol_dag(reduced).ok


def test_cli_compile_text_mermaid_verify_json_and_fail_closed_exit_code(tmp_path: Path) -> None:
    out_json = tmp_path / "compiled_dag.json"
    rc_ok = dag_cli_main(
        [
            "--text",
            "Prior to adding 10 uL proteinase K to Tube A, heat Tube A at 65 C for 10 min.",
            "--protocol-id",
            "cli_proto",
            "--out",
            str(out_json),
        ]
    )
    assert rc_ok == 0
    assert out_json.is_file()
    loaded = json.loads(out_json.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == PROTOCOL_DAG_SCHEMA_VERSION
    assert loaded["protocol_id"] == "cli_proto"

    # CLI --verify-json returns 0 on valid DAG
    assert dag_cli_main(["--verify-json", str(out_json)]) == 0

    # Tamper rank witness in JSON and verify CLI --verify-json returns non-zero (1)
    loaded["topological_rank"] = {"s0": 5, "s1": 0}
    bad_json = tmp_path / "bad_dag.json"
    bad_json.write_text(json.dumps(loaded), encoding="utf-8")
    assert dag_cli_main(["--verify-json", str(bad_json)]) == 1

    # Subprocess execution of `python -m protocol.dag_compiler --format mermaid`
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "protocol.dag_compiler",
            "--format",
            "mermaid",
            "--text",
            "Centrifuge the lysate at 12000xg for 10 min after incubating on ice for 15 min.",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    assert "flowchart TD" in proc.stdout

    # CLI returns exit code 1 on vague prose
    assert dag_cli_main(["--text", "Add some buffer and incubate briefly."]) == 1


def test_stdlib_only_import_and_compile_without_numpy_scipy_torch() -> None:
    code = (
        "import builtins, sys\n"
        "blocked = {'numpy', 'scipy', 'torch', 'transformers'}\n"
        "real_import = builtins.__import__\n"
        "def guarded_import(name, *args, **kwargs):\n"
        "    if name.split('.')[0] in blocked:\n"
        "        raise ImportError(f'Blocked non-stdlib import: {name}')\n"
        "    return real_import(name, *args, **kwargs)\n"
        "builtins.__import__ = guarded_import\n"
        "from protocol.dag_compiler import compile_prose_to_dag, verify_prose_protocol_dag\n"
        "dag = compile_prose_to_dag('Pellet cells at 4000xg for 5 min; transfer the supernatant to Tube B while resuspending the pellet in 200 uL lysis buffer.')\n"
        "assert verify_prose_protocol_dag(dag).ok\n"
        "assert len(dag.depth_layers[1]) == 2\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_llm_backend_end_to_end_response_extraction_across_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    sample_dag_payload = {
        "protocol_id": "provider_test",
        "nodes": [
            {
                "node_id": "s0",
                "op": "heat",
                "raw_text": "Heat Tube A at 65 C for 5 min.",
                "reads_resources": ["Tube_A"],
                "writes_resources": ["Tube_A"],
                "produced_entities": [],
                "consumed_entities": [],
                "params": {"temp_c": 65.0, "duration_s": 300.0},
            }
        ],
        "edges": [],
    }
    provider_envelopes = {
        "openai": {"choices": [{"message": {"content": json.dumps(sample_dag_payload)}}]},
        "gemini": {"candidates": [{"content": {"parts": [{"text": json.dumps(sample_dag_payload)}]}}]},
        "anthropic": {"content": [{"type": "tool_use", "name": "emit_protocol_dag", "input": sample_dag_payload}]},
    }

    for prov, envelope in provider_envelopes.items():
        monkeypatch.setattr(
            "urllib.request.urlopen",
            lambda _req, timeout=30.0, env=envelope: io.BytesIO(
                json.dumps(env).encode("utf-8")
            ),
        )
        be = LLMProseDAGBackend(provider=prov, api_key="dummy-key")
        out = be.generate("Heat Tube A at 65 C for 5 min.", protocol_id="provider_test")
        assert out["protocol_id"] == "provider_test"
        assert out["nodes"][0]["op"] == "heat"


def test_cegar_repairs_uncanonicalized_llm_shorthands_and_missing_waw_edges() -> None:
    prose = "Incubate Tube A at RT O/N; heat Tube A at 65 C for 10 min."

    def sloppy_llm(_prose: str, _feedback: list[str], _attempt: int) -> dict[str, Any]:
        return {
            "protocol_id": "sloppy_shorthand",
            "nodes": [
                {
                    "node_id": "s0",
                    "op": "incubate",
                    "raw_text": "Incubate Tube A at RT O/N",
                    "reads_resources": ["Tube_A"],
                    "writes_resources": ["Tube_A"],
                    "produced_entities": [],
                    "consumed_entities": [],
                    "params": {"temp_c": "RT", "duration_s": "O/N"},
                },
                {
                    "node_id": "s1",
                    "op": "heat",
                    "raw_text": "heat Tube A at 65 C for 10 min",
                    "reads_resources": ["Tube_A"],
                    "writes_resources": ["Tube_A"],
                    "produced_entities": [],
                    "consumed_entities": [],
                    "params": {"temp_c": 65.0, "duration_s": 600.0},
                },
            ],
            "edges": [],  # Missing WAW/RAW edge on Tube_A AND string shorthands!
        }

    dag = compile_prose_to_dag(prose, llm_backend=sloppy_llm, max_repairs=2)
    assert verify_prose_protocol_dag(dag).ok
    assert dag.nodes[0].params["temp_c"] == pytest.approx(25.0)
    assert dag.nodes[0].params["duration_s"] == pytest.approx(43200.0)
    assert len(dag.edges) == 1
    assert dag.edges[0].src == "s0" and dag.edges[0].dst == "s1"


def test_cli_input_file_and_graphviz_dot_export(tmp_path: Path) -> None:
    in_txt = tmp_path / "bench_proto.txt"
    out_dot = tmp_path / "bench_proto.dot"
    in_txt.write_text(
        "Pellet cells at 4000xg for 5 min; wash the pellet twice with 500 uL cold PBS.\n",
        encoding="utf-8",
    )
    rc = dag_cli_main(
        [
            "--input",
            str(in_txt),
            "--format",
            "dot",
            "--transitive-reduction",
            "--out",
            str(out_dot),
        ]
    )
    assert rc == 0
    dot_text = out_dot.read_text(encoding="utf-8")
    assert "digraph bench_proto" in dot_text
    assert '"s0" -> "s1"' in dot_text
    assert '"s1" -> "s2"' in dot_text


def test_verifier_rejects_self_loop_dangling_endpoint_and_invalid_edge_kind() -> None:
    n0 = ProtocolStepNode(
        node_id="s0",
        op="vortex",
        raw_text="Vortex Tube A for 10 s.",
        reads_resources=["Tube_A"],
        writes_resources=["Tube_A"],
        params={"duration_s": 10.0},
    )
    bad_dag = ProtocolDAG(
        protocol_id="edge_integrity",
        nodes=[n0],
        edges=[
            DependencyEdge(src="s0", dst="s0", kind="RAW", resource="Tube_A"),
            DependencyEdge(src="s0", dst="s_missing", kind="UNKNOWN_KIND"),
        ],
    )
    report = verify_prose_protocol_dag(bad_dag)
    assert not report.ok
    codes = {v.code for v in report.violations}
    assert {"SELF_LOOP_EDGE", "DANGLING_EDGE_ENDPOINT", "INVALID_EDGE_KIND"} <= codes


def test_expanded_vague_quantity_patterns_aligned_with_lexicon_v1() -> None:
    from protocol.dag_compiler import VagueParameterRejectionRule

    rule = VagueParameterRejectionRule()
    for phrase in (
        "Add a scoop of NaCl to Tube A.",
        "Add a spatula tip of catalyst to Tube A.",
        "Add a dab of oil.",
        "Add a minimal amount of DMSO.",
        "Add buffer enough to submerge the gel.",
        "Top up water q.s. to 10 mL.",
        "Add reagent as required.",
        "Add unmeasured buffer.",
    ):
        viols = rule.scan_text(phrase)
        assert viols, f"Missed vague phrase: {phrase}"
        assert viols[0].code == "VAGUE_PARAMETER"
