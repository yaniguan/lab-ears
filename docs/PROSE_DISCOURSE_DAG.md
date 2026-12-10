# Discourse-Aware Wet-Lab Prose-to-`ProtocolDAG` Compiler & Formal Verifier

> **Repository**: `lab-ears` (`L2 · Auditory & Protocol Sensory Cortex`)  
> **Module**: `protocol/dag_compiler.py`  
> **Wire Schema**: `autolab-protocol-dag/v1`  
> **Runtime Dependencies**: 100% Python Standard Library (`urllib.request`, `json`, `re`, `hashlib`, `math`)

---

## 1. Overview & Motivation

Written wet-lab protocols frequently diverge from sequential program order. Bench biologists write **retroactive subordinate clauses** (*"Centrifuge the lysate at 12000xg for 10 min after incubating on ice for 15 min"*), **implicit vessel/phase coreferences** (*"Pellet cells at 4000xg for 5 min; transfer the supernatant to Tube B while resuspending the pellet in 200 uL lysis buffer"*), **colloquial shorthands** (`RT`, `on ice`, `ice-bath`, `dry ice`, `O/N`), **looped washes** (`wash the pellet 3x with 500 uL cold PBS`), and occasionally **underspecified prose** (*"add some buffer"*, *"incubate briefly"*).

Naive sentence-order execution causes catastrophic laboratory errors: centrifuging un-lysed or un-incubated samples, pipetting orphan derived phases (`the supernatant` or `the pellet`) before phase separation, racing concurrent robotic arms on the same vessel, or hallucinating arbitrary numbers for vague instructions.

`protocol/dag_compiler.py` bridges `lab-ears`'s 17-state `LinearChainSpanTagger` (`protocol/learned_tagger.py`) and quantitative regex normalizer (`demo/parse_protocol.py`) with a **discourse-aware `ProtocolDAG` compiler**, a **stdlib HTTPS JSON-schema LLM adapter** (`LLMProseDAGBackend`), a **formal graph & temporal verifier** (`verify_prose_protocol_dag`), and a **Counterexample-Guided Abstraction Refinement (CEGAR) self-repair loop** (`max_repairs=3`).

---

## 2. Architecture & Compilation Pipeline

```mermaid
flowchart TD
    Prose["Wet-Lab Protocol Prose"] --> VagueGate["Stage 0: VagueParameterRejectionRule (Fail-Closed)"]
    VagueGate --> BIOES["Stage 1: tokenize_protocol_lines + LinearChainSpanTagger BIOES + Shorthand Grounding"]
    BIOES --> Synth["Stage 2: Candidate Synthesis (Offline Discourse Resolver or LLMProseDAGBackend)"]
    Synth --> Verifier["Stage 3: Formal Verifier (verify_prose_protocol_dag)"]
    Verifier -->|"VerificationReport.ok == True"| VerifiedDAG["Verified autolab-protocol-dag/v1 ProtocolDAG"]
    Verifier -->|"Repairable Counterexample (attempt <= max_repairs)"| CEGAR["Stage 4: CEGAR Feedback + Symbolic Graph Repair"]
    CEGAR --> Synth
    Verifier -->|"Orphan Phase / Vague Param / Unrepairable"| FailClosed["Fail-Closed ProtocolCompilationError"]
```

### Key Components

1. **BIOES + Quantitative Span Grounding (`ShorthandCanonicalizationRule`)**:
   - Tokenizes each step via `protocol.learned_tagger.tokenize_protocol_lines`, merges spans from an optional fitted `LinearChainSpanTagger` (`.json.gz` bundle) with `demo.parse_protocol.find_spans` and wet-lab shorthand matchers, and projects spans onto 17-state `BIOES` token tags (`B-Amount`, `E-Amount`, `S-Temperature`, `B-Time`, `E-Speed`, etc.).
2. **Pluggable `LLMProseDAGBackend`**:
   - Uses 100% Python stdlib `urllib.request` HTTPS POST requests with strict JSON-schema output constraints for:
     - **OpenAI-compatible** (`/v1/chat/completions`, `OPENAI_API_KEY`, `response_format.type = "json_schema"`), HTTP LLM backends have no default model: pass `model=...` (or `--model`) or set the `LLM_MODEL` environment variable.
     - **Google Gemini** (`generateContent`, `GEMINI_API_KEY`, `responseMimeType = "application/json"` + `responseSchema`),
     - **Anthropic** (`/v1/messages`, `ANTHROPIC_API_KEY`, structured `emit_protocol_dag` tool `input_schema`),
     - **Custom Python callables** for deterministic offline testing and fault-injection CEGAR benchmarks,
     - **Offline deterministic discourse compiler** (`provider="offline"`, default) requiring zero network access.
3. **Deterministic Discourse Rules**:
   - `ShorthandCanonicalizationRule`
   - `VagueParameterRejectionRule`
   - `RetroactiveClauseOrderRule`
   - `PhaseSplitProvenanceRule`

---

## 3. Discourse-to-Execution Transformations

### 3.1 Retroactive Temporal Clause Inversion

Natural-language subordinators (`after`, `once`, `as soon as`, `following`, `prior to`, `before`, `ahead of`) invert surface text order relative to physical execution order:

- *"Centrifuge the lysate at 12000xg for 10 min after incubating on ice for 15 min."*
- *"Prior to adding 10 uL proteinase K to Tube A, heat Tube A at 65 C for 10 min."*
- *"Add 50 uL elution buffer once the column has been spun dry for 2 min."*

```mermaid
flowchart TD
    subgraph SurfaceText["Surface Text Order (Naive Buggy Order)"]
        t0["Clause 1: Centrifuge lysate (12000 xg, 600 s)"] -.->|"Textual order"| t1["Clause 2: after incubating on ice (4 C, 900 s)"]
    end
    subgraph CompiledDAG["Compiled Causal Execution Order (autolab-protocol-dag/v1)"]
        s0["s0: incubate [Tube_A] (4 C, 900 s, rank=0)"] -->|"DISCOURSE_AFTER: Tube_A"| s1["s1: centrifuge [Tube_A] (12000 xg, 600 s, rank=1)"]
    end
```

Notice how vessel coreference is resolved simultaneously: in *"Centrifuge the lysate at 12000xg for 10 min after incubating on ice for 15 min"*, the subordinate gerund clause *"incubating on ice for 15 min"* inherits `Tube_A` from its matrix clause before causal inversion places `s0 (incubate)` strictly ahead of `s1 (centrifuge)`.

### 3.2 `centrifuge` Phase-Split Parallel Branches & Fork-Join Merging

When centrifugation separates a sample into disjoint physical phases (`supernatant` and `pellet`), downstream manipulations targeting distinct vessels execute concurrently (`depth_layers` width $\ge 2$) and re-synchronize cleanly when combined:

> *"Pellet cells at 4000xg for 5 min; transfer the supernatant to Tube B while resuspending the pellet in 200 uL lysis buffer; then combine Tube B into Tube A."*

```mermaid
flowchart TD
    s0["s0: centrifuge [Tube_A] (4000 xg, 300 s) -> produces supernatant, pellet"]
    s1["s1: transfer [supernatant -> Tube_B] (consumes supernatant)"]
    s2["s2: resuspend [Tube_A] (200 uL, 200000 nL, consumes pellet)"]
    s3["s3: combine [Tube_B + Tube_A -> Tube_A]"]

    s0 -->|"PHASE_SPLIT: supernatant"| s1
    s0 -->|"PHASE_SPLIT: pellet"| s2
    s1 -->|"RAW: Tube_B"| s3
    s2 -->|"RAW: Tube_A"| s3
```

- **`depth_layers`**: `[["s0"], ["s1", "s2"], ["s3"]]` (`len(depth_layers[1]) == 2`).
- **Concurrent Discourse Connectives**: Clauses linked by `while`, `meanwhile`, `in parallel`, `simultaneously`, or `in a separate tube` allocate disjoint vessel identifiers (`Tube_B`, `Tube_C`, ...) and avoid artificial serializing edges while preserving downstream coreference (`the separate tube` $\mapsto$ `Tube_B`).
- **Loop Unrolling (`3x wash`)**: Iterative instructions such as *"wash the pellet 3x with 500 uL cold PBS"* expand deterministically into causally chained `WAW` nodes (`repeat_index = 1, 2, 3`, `repeat_total = 3`, `volume_ul = 500.0`, `volume_nl = 500000`, `temp_c = 4.0`), or retain `repeat_count = 3` when `--no-unroll-repeats` is specified.

---

## 4. Shorthand Canonicalization & Vague-Parameter Rejection

### 4.1 Canonical Wet-Lab Shorthands

| Prose Shorthand | Canonical Parameter | Canonical Value | Notes |
|---|---|---:|---|
| `RT`, `room temperature`, `room temp`, `ambient` | `params["temp_c"]` | `25.0` (`°C`) | Excludes `RT-PCR`, `RT-qPCR`, `RT buffer`, `RT mix` |
| `ice`, `on ice`, `ice-bath`, `ice-cold`, `cold PBS` | `params["temp_c"]` | `4.0` (`°C`) | Consistent wet-lab ice-bath / cold-room canonicalization |
| `dry ice`, `on dry ice` | `params["temp_c"]` | `-78.0` (`°C`) | Sublimation point of solid $\text{CO}_2$ |
| `liquid nitrogen`, `LN2` | `params["temp_c"]` | `-196.0` (`°C`) | Boiling point of $\text{LN}_2$ |
| `O/N`, `overnight` | `params["duration_s"]` | `43200.0` (`s`) | Canonical `12 h` incubation |
| `50 µL`, `50 μL`, `0.05 mL`, `50,000 nL` | `params["volume_nl"]` & `params["volume_ul"]` | `50000` (`nL`) & `50.0` (`uL`) | Exact integer nanoliters + float microliters |

### 4.2 Fail-Closed Vague-Parameter & Anti-Hallucination Gate

`VagueParameterRejectionRule` fails closed (`VagueParameterError`) whenever prose omits concrete physical setpoints or uses qualitative hedges:
- **Vague Amounts**: *"add some buffer"*, *"a splash of ethanol"*, *"a few drops of water"*, *"a pinch of salt"*, or bare reagent additions without numeric volume/mass/concentration.
- **Vague Durations**: *"incubate briefly"*, *"spin for a while"*, *"vortex for a few seconds"*, *"wait a moment"*.
- **Vague Speeds / Temperatures**: *"spin gently"*, *"centrifuge at low speed"*, *"warm slightly"*.
- **Anti-Hallucination Check**: Even if an external LLM backend invents numbers (`volume_ul = 100.0`) for *"add some buffer"*, the verifier cross-checks numeric parameters against grounded spans in `raw_text` and rejects ungrounded setpoints (`UNGROUNDED_HALLUCINATED_NUMBER`).

---

## 5. Formal Verification Invariants (`verify_prose_protocol_dag`)

Given $G = (V, E)$, `verify_prose_protocol_dag(dag)` returns a `VerificationReport` certifying four formal invariants alongside the four deterministic discourse rules:

1. **Strict Topological Rank Acyclicity Witness**:
   $$\forall (u, v) \in E, \quad \tau(u) < \tau(v)$$
   Every node carries an integer rank $\tau: V \to \mathbb{Z}$. Any directed cycle $v_0 \to v_1 \to \dots \to v_0$, self-loop, or corrupted rank certificate immediately violates strict monotonicity and produces an explicit cycle witness path.

2. **Derived-Phase Entity Provenance Continuity**:
   - Producer semantics:
     - `centrifuge` / `spin` / `pellet` $\to \{\texttt{supernatant}, \texttt{pellet}\}$ (plus `\texttt{flow-through}` on spin columns)
     - `filter` $\to \{\texttt{filtrate}, \texttt{retentate}\}$
     - `elute` $\to \{\texttt{eluate}\}$
     - `lyse` / `sonicate` $\to \{\texttt{lysate}\}$
   - Every node $v \in V$ consuming a strict derived entity $e \in \{\texttt{supernatant}, \texttt{pellet}, \texttt{filtrate}, \texttt{retentate}, \texttt{eluate}, \texttt{flow-through}\}$ (or `\texttt{lysate}` when marked derived or produced within the protocol) must satisfy:
     $$\exists u \in V \text{ such that } u \prec^+ v \;\land\; e \in \text{produced\_entities}(u)$$
   - Distinguishes **orphan consumption** (`ENTITY_PROVENANCE_ORPHAN` — no producer exists in $V$, failing closed) from **inverted clause ordering** (`ENTITY_PROVENANCE_UNORDERED` — producer exists in $V$ without $u \prec^+ v$, repaired automatically by CEGAR).

3. **Bernstein `RAW`/`WAR`/`WAW` Vessel Hazard Completeness & Confluence**:
   - For every unordered pair of distinct nodes $\{u, v\} \subseteq V$:
     $$\big(W(u) \cap R(v)\big) \cup \big(R(u) \cap W(v)\big) \cup \big(W(u) \cap W(v)\big) \neq \emptyset \implies (u \prec^+ v) \lor (v \prec^+ u)$$
   - In addition to static pairwise conflict checking, the verifier executes forward-priority and reverse-priority Kahn topological linearizations over a symbolic Herbrand vessel-state machine, certifying that concurrent branches commute to the exact same final vessel and observation states.

4. **Physical Parameter Bounds & Bellman-Ford STN Temporal Feasibility**:
   - Enforces $\text{volume\_ul} \ge 0$, $\text{volume\_nl} \in \mathbb{Z}_{\ge 0}$, $\text{duration\_s} \ge 0$, $\text{speed\_rcf} \ge 0$, $\text{speed\_rpm} \ge 0$, and $T \ge -273.15\,^\circ\text{C}$.
   - Encodes every edge $e = (u, v)$ with execution duration $d(u) \ge 0$ and lag window $[L_e, U_e]$ (`[min_lag_s, max_lag_s]`) as a Simple Temporal Network (STN) over start times $t(u) \ge 0$:
     $$t(u) - t(v) \le -(d(u) + L_e), \qquad t(v) - t(u) \le d(u) + U_e, \qquad 0 - t(u) \le 0$$
   - Runs Bellman-Ford in $O(|V|\cdot|E|)$ time to reject negative-weight cycles (`TEMPORAL_DEADLINE_INFEASIBLE`) and extract the pointwise-earliest feasible start schedule $t_{\min}(u) = -d_{\text{to } z}[u]$.

---

## 6. CLI & Python Usage

### Command-Line Interface

```powershell
# Compile inline wet-lab prose to canonical autolab-protocol-dag/v1 JSON
python -m protocol.dag_compiler --text "Centrifuge the lysate at 12000xg for 10 min after incubating on ice for 15 min."

# Export Mermaid flowchart TD for a parallel centrifuge phase-split protocol
python -m protocol.dag_compiler --format mermaid --text "Pellet cells at 4000xg for 5 min; transfer the supernatant to Tube B while resuspending the pellet in 200 uL lysis buffer."

# Export Graphviz DOT with transitive reduction
python -m protocol.dag_compiler --format dot --transitive-reduction --text "Prior to adding 10 uL proteinase K to Tube A, heat Tube A at 65 C for 10 min."

# Formally verify an existing autolab-protocol-dag/v1 JSON artifact
python -m protocol.dag_compiler --verify-json path/to/dag.json
```

### Python API

```python
from protocol.dag_compiler import (
    ProseProtocolDAGCompiler,
    compile_prose_to_dag,
    verify_prose_protocol_dag,
)

dag = compile_prose_to_dag(
    "Pellet cells at 4000xg for 5 min; "
    "transfer the supernatant to Tube B while resuspending the pellet in 200 uL lysis buffer."
)
report = verify_prose_protocol_dag(dag)
assert report.ok
assert len(dag.depth_layers[1]) == 2  # Parallel supernatant/Tube_B & pellet/Tube_A branches
```
