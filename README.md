# lab-ears

Teach a lab agent to *listen*: turn spoken goals, written protocols and instrument logs into clear, checkable steps, and notice when a machine sounds wrong.

## Where it fits

In the lab agent on [yaniguan.github.io](https://yaniguan.github.io/), the ears are planned. They take chemistry and biology protocols, a scientist's goal by voice or chat, and instrument logs and alarms, and pass clear steps to the brain (YLM, a model that reads text and 3D molecular geometry together). This repo covers two sensory tracks: extracting and normalizing quantitative spans from wet-lab protocol text (both a zero-dependency rule-based baseline and a zero-leakage structured linear-chain BIOES sequence tagger) and unsupervised acoustic anomaly / cross-modal pipetting fault monitoring with speech-band privacy filtering.

## Protocol Span Extraction: Rule-Based Baseline vs. Zero-Leakage Learned BIOES Tagger

### 1. Rule-Based Regex Baseline (`demo/parse_protocol.py`)

A zero-dependency regular-expression extractor (`demo/parse_protocol.py`, standard library only) finds **Amount, Temperature, Time and Speed** (plus optional **Concentration**) spans in wet-lab protocols, normalizes them into canonical Auto-Lab units (`parse_quantities()`), and scores them against the Wet Lab Protocols (WLP) corpus (622 protocols across `train`/`dev`/`test`, commit `1f51ae6e620a5aa3590acf725713f430783f56d7`). Overlap metrics (`P_overlap`, `R_overlap`, `F1_overlap`) use 1-to-1 maximum bipartite matching.

> **Important split-hygiene note**: The regular-expression rules in `demo/parse_protocol.py` were iteratively refined while inspecting `WLP/test` errors (Issues `#3`–`#8`, `#28`), so `WLP/test` is **not** a strictly held-out split for the regex baseline. On the larger `WLP/train` split (`374` protocols), regex `Amount` exact F1 drops to `0.771` (`Temperature` `0.786`). CI diffs `python demo/parse_protocol.py data/WLP-Dataset/test` directly against `demo/output.txt` so committed numbers cannot drift.

```bash
git clone https://github.com/chaitanya2334/WLP-Dataset data/WLP-Dataset
git -C data/WLP-Dataset checkout 1f51ae6e620a5aa3590acf725713f430783f56d7
python demo/parse_protocol.py data/WLP-Dataset/test --min-f1 0.78
```

Exact output (`demo/output.txt`, pinned WLP `test` split, CPU only):

```text
protocols: 125 (discontinuous_gold: 2, skipped_discontinuous: 0)
label           gold  pred  P_exact  R_exact F1_exact  P_overlap  R_overlap F1_overlap
Amount          1013  1121    0.764    0.845    0.802      0.779      0.862      0.818
Temperature      509   583    0.806    0.923    0.861      0.851      0.974      0.908
Time             812   801    0.915    0.903    0.909      0.944      0.931      0.937
Speed            155   146    0.863    0.813    0.837      0.932      0.877      0.904
```

### 2. Frontier Zero-Leakage Linear-Chain BIOES Span Tagger (`protocol/learned_tagger.py`)

To eliminate test-split rule tuning, `protocol/learned_tagger.py` implements `LinearChainSpanTagger`: an offset-preserving sub-token sequence tagger trained with cost-augmented Passive-Aggressive (`PA-II`) max-margin structured updates and constrained 17-state `BIOES` Viterbi decoding over purely lexical, orthographic, numeric-magnitude, and local-window features (`273,555` features, safe non-pickle `.json.gz` serialization, pure-Python fallback when `numpy` is absent).

- **Strict zero-leakage protocol**: Vocabulary and weights are fit **exclusively** on `WLP/train` (`374` protocols); hyperparameters (`c_pa=0.25, fn_cost=1.30, epochs=14`) were selected **exclusively** on `WLP/dev` (`123` protocols); and `WLP/test` (`125` protocols) was evaluated once (`results/wlp_learned_vs_rules.json`).
- **Upstream WLP duplicate audit**: SHA-256 content auditing in `evaluate_folder()` also detects `2` `dev` protocols and `4` `test` protocols in upstream `chaitanya2334/WLP-Dataset` whose raw `.txt` text duplicates a `train` protocol; on the `121` strictly unseen-SHA256 `test` protocols, `LinearChainSpanTagger` still achieves **`0.8751` exact / `0.8965` overlap micro-F1**.

```bash
python -m protocol.learned_tagger \
    --train data/WLP-Dataset/train \
    --dev data/WLP-Dataset/dev \
    --test data/WLP-Dataset/test \
    --tune-on-dev \
    --external-jsonl data/bioprobench/protocols.jsonl data/bioplanner_bioprot/protocols.jsonl \
    --out results/wlp_learned_vs_rules.json
```

### Side-by-Side WLP Results Across All Splits (`results/wlp_learned_vs_rules.json`)

| Split (`protocols`) | Label | Gold | Rule-Based Pred | Rule-Based `F1_exact` / `F1_overlap` | Learned BIOES Pred | Learned BIOES `F1_exact` / `F1_overlap` |
|---|---|---:|---:|---:|---:|---:|
| **`train` (`374`)** | `Amount` | 2,814 | 3,339 | 0.7713 / 0.8006 | 2,885 | **0.9391 / 0.9493** |
| | `Temperature` | 1,400 | 1,775 | 0.7861 / 0.8315 | 1,478 | **0.9298 / 0.9437** |
| | `Time` | 2,100 | 2,199 | 0.8635 / 0.9044 | 2,176 | **0.9584 / 0.9687** |
| | `Speed` | 591 | 536 | 0.8429 / 0.8944 | 598 | **0.9689 / 0.9807** |
| | **Micro (`train`)** | **6,905** | **7,849** | **0.8068 / 0.8447** | **7,137** | **0.9456 / 0.9567** |
| **`dev` (`123`)** | `Amount` | 977 | 1,074 | 0.8025 / 0.8406 | 941 | **0.8311 / 0.8624** |
| | `Temperature` | 460 | 571 | 0.8516 / 0.8807 | 470 | **0.9183 / 0.9376** |
| | `Time` | 679 | 688 | 0.9042 / 0.9334 | 680 | **0.9257 / 0.9522** |
| | `Speed` | 215 | 213 | 0.8178 / 0.8972 | 212 | **0.8478 / 0.9087** |
| | **Micro (`dev`)** | **2,331** | **2,546** | **0.8427 / 0.8800** | **2,303** | **0.8779 / 0.9081** |
| **`test` (`125`)** | `Amount` | 1,013 | 1,121 | 0.8022 / 0.8182 | 1,036 | **0.8199 / 0.8316** |
| | `Temperature` | 509 | 583 | 0.8608 / 0.9084 | 507 | **0.9134 / 0.9390** |
| | `Time` | 812 | 801 | 0.9089 / 0.9374 | 790 | **0.9164 / 0.9463** |
| | `Speed` | 155 | 146 | 0.8372 / 0.9037 | 166 | **0.9159 / 0.9408** |
| | **Micro (`test`)** | **2,489** | **2,651** | **0.8502 / 0.8798** | **2,499** | **0.8761 / 0.8974** |
| **`pooled` (`622`)** | `Amount` | 4,804 | 5,534 | 0.7839 / 0.8121 | 4,862 | **0.8924 / 0.9071** |
| | `Temperature` | 2,369 | 2,929 | 0.8143 / 0.8569 | 2,455 | **0.9241 / 0.9415** |
| | `Time` | 3,591 | 3,688 | 0.8812 / 0.9172 | 3,646 | **0.9429 / 0.9606** |
| | `Speed` | 961 | 895 | 0.8362 / 0.8966 | 976 | **0.9334 / 0.9582** |
| | **Micro (`pooled`)** | **11,725** | **13,046** | **0.8229 / 0.8589** | **11,939** | **0.9177 / 0.9347** |

Even against regex rules that were previously tuned with `WLP/test` errors visible, the zero-leakage `LinearChainSpanTagger` improves held-out `WLP/test` exact micro-F1 from **`0.8502` to `0.8761`** (`+2.59` points), lifting `Speed` (`0.8372 -> 0.9159`, capturing qualitative phrases like `maximum speed` / `full speed`) and `Temperature` (`0.8608 -> 0.9134`, cutting bare-token false positives).

**Zero-Shot External Corpus Transfer (`BioProBench` & `BioPlanner`)**:
- **`BioProBench` (`PQA`, `1,200` protocols)**: Extracts `1,495` normalized spans across `720` quantitative protocols (`607` `Amount`, `356` `Temperature`, `419` `Time`, `113` `Speed`), with `0.8712` exact / `0.8775` overlap cross-extractor agreement against `demo/parse_protocol.py`.
- **`BioPlanner` (`BioProt`, `8` full `protocols.io` SOPs)**: Extracts `107` spans across `8/8` protocols (`46` `Amount`, `20` `Temperature`, `34` `Time`, `7` `Speed`), with `0.8814` exact / `0.8898` overlap agreement.

### 3. GPU Scientific Transformer + Constrained 17-State BIOES CRF (`protocol/neural_tagger.py`)

For GPU-accelerated generalization to unseen wet-lab phrasing, `protocol/neural_tagger.py` (`scripts/train_wlp_gpu.py`) implements `TransformerBioesCrfTagger`:
- **Pretrained Scientific Encoder + First-Piece Subword Pooling**: Pairs `allenai/scibert_scivocab_uncased` (configurable via `--encoder`) with truncation-free multi-line protocol windowing, first-piece subword gathering, and deterministic orthographic case/spacing/numeric-bucket embeddings (`mM` vs `mm`, `C`, `U`, `RT`).
- **Constrained 17-State `BIOES` Linear-Chain CRF (`ConstrainedBioesCrf`)**: Computes exact log-semiring `forward_log_partition` and exact constrained Viterbi decoding enforcing legal `BIOES` start, transition, and end constraints, followed by exact character-offset span reconstruction and canonical `parse_quantities()` unit normalization under strict `WLP/train -> WLP/dev -> WLP/test` zero-leakage 3-seed evaluation (`0, 1, 2`).

```bash
python scripts/train_wlp_gpu.py \
    --train data/WLP-Dataset/train \
    --dev data/WLP-Dataset/dev \
    --test data/WLP-Dataset/test \
    --tune-on-dev \
    --external-jsonl data/bioprobench/protocols.jsonl data/bioplanner_bioprot/protocols.jsonl \
    --out results/wlp_neural_gpu.json
```

**Archived GPU run (`results/wlp_neural_gpu.json`, `NVIDIA L40S`, seeds `0, 1, 2`)**: `encoder_lr=3e-05` and `fn_margin=0.15` were selected on `WLP/dev` (`0.8822` dev exact micro-F1 vs `0.8778` for `4e-05` / `0.25`). Held-out `WLP/test` micro-F1 is **`0.8804 ± 0.0046`** exact (per seed `0.8763`, `0.8854`, `0.8794`) and `0.9038 ± 0.0027` overlap, with `0.8789 ± 0.0054` exact on the `121` unseen-text test protocols. `Amount` remains the weakest label (`0.8241 ± 0.0061` exact F1). The PA-II linear-chain reference re-scored in the same receipt reaches `0.8761` and the rule-based reference `0.8502` test exact micro-F1. Values are mean ± sample std across seeds as stored in the receipt.

### 4. Pretrained Span-Classifier Baseline Harness (`protocol/span_baseline.py`, Issue #45)

`protocol/span_baseline.py` scores any extractor exposing `find_spans(text)` with the same BRAT loader, bipartite overlap scorer, unseen-SHA256 subset and `parse_quantities()` normalization as `LinearChainSpanTagger`. On `WLP/dev` it reproduces the committed tagger row exactly (`0.8779` exact / `0.9081` overlap micro-F1). `GlinerSpanExtractor` wraps a GLiNER(-BioMed) model with plain-language prompts for the four labels, and `scripts/train_wlp_gliner.py` fine-tunes it on `WLP/train`, selects checkpoint and threshold on `WLP/dev` only, and scores `WLP/test` once with `--score-test`. Fine-tuning needs `pip install gliner` and a GPU node; no GLiNER results are committed yet.

`scripts/wlp_amount_errors.py` splits the tagger's dev-only exact-match errors into boundary, type confusion, missed and spurious (`results/wlp_amount_error_breakdown_dev.json`). For `Amount` on `WLP/dev` (`977` gold, `941` predicted, `797` exact matches): `30` boundary errors (`26` too narrow, `4` too wide), `0` type confusions, `150` missed and `114` spurious spans, so boundary errors account for `18.5%` of the `324` exact-match errors.

```bash
python scripts/wlp_amount_errors.py --train data/WLP-Dataset/train --dev data/WLP-Dataset/dev
python scripts/train_wlp_gliner.py --zero-shot --out results/wlp_gliner_biomed_zeroshot_dev.json
python scripts/train_wlp_gliner.py --seeds 0 1 2 --device cuda --score-test \
    --external-jsonl data/bioprobench/protocols.jsonl --out results/wlp_gliner_biomed.json
```

## Machine Sounds (`acoustic/`)

Instruments often sound wrong before they fail: a worn bearing grinds, an unbalanced rotor knocks, a pump stalls. `acoustic/` learns what normal sounds like for one machine and flags clips or live streaming windows that do not fit. It never sees an anomaly in training.

- **Features**: 64-bin HTK log-mel spectrogram (`16 kHz`, `1024`-point Hann STFT, hop `512`), `numpy` and `scipy` only, dtype-exact PCM scaling (`uint8`/`int16`/`int32`/`float32`).
- **Detectors**: `gaussian` (unsquared Mahalanobis distance with `LedoitWolf` shrinkage covariance), `knn` (mean Euclidean distance to the `5` nearest standardized normal clips), `autoencoder` (dense `128-128-8-128-128` on `5` stacked frames).
- **Data**: `fan`, `valve`, and `bearing` from the [DCASE 2023 Task 2 development set](https://zenodo.org/records/7882613) (`CC-BY-4.0`, `1,000` normal `10 s` training clips + `200` `10 s` test clips per machine). No audio is committed to git.

```bash
pip install -r acoustic/requirements.txt
python -m acoustic.fetch_dcase2023 --machines fan valve bearing
python -m acoustic.evaluate --data data/dcase2023 --machines fan valve bearing
python -m acoustic.evaluate --data data/dcase2023 --machines valve --speech-band drop --detectors gaussian knn --streaming-window-s 2.0
python -m pytest -p no:cacheprovider -v
```

### Offline 10 s Clip Benchmark (`results/dcase2023_cpu.json`, 1 CPU thread)

| Machine | Detector | Fullband `AUC_src` / `AUC_tgt` / `pAUC` | Speech-Dropped `AUC_src` / `AUC_tgt` / `pAUC` | Fit Time (Full / Drop) | Latency per 10 s Clip (Median / p95, Drop) |
|---|---|---:|---:|---:|---:|
| `fan` | `gaussian` | 0.4744 / 0.4984 / 0.5505 | 0.5160 / 0.4476 / 0.5274 | 0.1 / 0.1 s | 6.0 / 6.3 ms |
| `fan` | `knn` | 0.4036 / 0.4612 / 0.5174 | 0.4832 / 0.4012 / 0.5016 | 0.1 / 0.1 s | 6.4 / 6.9 ms |
| `fan` | `autoencoder` | 0.7596 / 0.5184 / 0.5900 | 0.4676 / 0.4076 / 0.5853 | 15.2 / 10.1 s | 6.7 / 7.4 ms |
| `valve` | `gaussian` | 0.6848 / 0.5252 / 0.5011 | 0.7368 / 0.6896 / 0.5126 | 0.1 / 0.1 s | 5.9 / 6.3 ms |
| `valve` | `knn` | 0.5848 / 0.4520 / 0.4911 | 0.6348 / 0.4704 / 0.5000 | 0.1 / 0.1 s | 6.5 / 8.2 ms |
| `valve` | `autoencoder` | 0.5688 / 0.4552 / 0.5200 | 0.5360 / 0.5604 / 0.5095 | 17.0 / 10.6 s | 6.4 / 7.5 ms |
| `bearing` | `gaussian` | 0.6888 / 0.5440 / 0.5421 | 0.5272 / 0.5332 / 0.5211 | 0.1 / 0.1 s | 6.2 / 6.6 ms |
| `bearing` | `knn` | 0.6608 / 0.5128 / 0.5232 | 0.5432 / 0.4628 / 0.5174 | 0.1 / 0.0 s | 6.9 / 8.1 ms |
| `bearing` | `autoencoder` | 0.7184 / 0.5248 / 0.5247 | 0.5584 / 0.5440 / 0.5347 | 16.7 / 11.3 s | 6.7 / 7.2 ms |

Harmonic mean across the nine metrics (`{fan, valve, bearing} x {AUC_source, AUC_target, pAUC}`):
- **Fullband (`drop_speech_band=False`)**: `autoencoder` **`0.5617`**, `gaussian` **`0.5479`**, `knn` **`0.5025`**.
- **Speech-band dropped (`drop_speech_band=True`, `full_hann_skirt_plus_pre_stft_notch`)**: `gaussian` **`0.5449`**, `autoencoder` **`0.5169`**, `knn` **`0.4947`**.

### Window-Matched 2.0 s Causal Streaming Calibration (`valve`, `--speech-band drop`, Issue #36)

Streaming thresholds are calibrated via clip-grouped 20-fold out-of-fold conformal calibration (`oof_chunk_conformal`) across **all `1,000` normal training clips** sliced at the exact same `(window_s=2.0, hop_s=1.0)` window scored at stream time (`9,000` OOF normal chunks). Serialized `.npz`/`.json` detector bundles store `calibration_window_s` and `calibration_hop_s`, and `monitor_stream()` rejects mismatched `window_s` with `ValueError` unless `allow_window_mismatch=True`. Because DCASE clips carry no anomaly-onset timestamps, first-alert timing from clip start is reported as `time_to_first_flag_s_median`.

| Machine | Detector | Calibration Mode (`q=0.99`) | Target Chunk FPR (`1 - q`) | Measured Normal-Chunk FPR (`flagged / total`) | False Alarms / Hour | Median Time to First Flag | Chunk Latency (Median / p95) | Streaming `pAUC` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `valve` | `gaussian` | `oof_chunk_conformal` | `0.0100` | **`0.0133`** (`12 / 900`, `1.33x`) | `43.2` | `8.5 s` | `0.59 / 0.66 ms` | `0.5084` |
| `valve` | `knn` | `oof_chunk_conformal` | `0.0100` | **`0.0078`** (`7 / 900`, `0.78x`) | `25.2` | `4.0 s` | `0.78 / 0.90 ms` | `0.5084` |

### GPU Multi-Resolution Spectral ConvNeXt Masked-Patch Detector (`acoustic/spectral_convnext.py`)

To preserve both impulsive `valve` transients (`15–30 ms`) and narrowband `fan` blade-pass harmonics under `[300, 3400] Hz` speech-band privacy excision and `source -> target` domain shift, `acoustic/spectral_convnext.py` (`scripts/train_dcase_gpu.py`) implements `MultiResSpectralConvNeXtDetector`:
- **Privacy-Preserving Multi-Resolution Log-Mel + Spectral Flux Front-End (`multi_res_featurize`)**: Computes aligned `512`-, `1024`-, and `2048`-point Hann STFTs plus positive half-wave spectral flux while enforcing pre-STFT `[300, 3400] Hz` full-clip zeroing and per-resolution Hann-skirt (`2 * SR / n_fft`) filterbank exclusion inside `[[0, 255], [3464, 8000]] Hz`.
- **Dual-Normalized 2D ConvNeXt Masked-Patch Autoencoder + Subspace Local Mahalanobis kNN**: Fuses per-clip temporal instance normalization and global spectral normalization inside a 2D depthwise-separable ConvNeXt masked-patch autoencoder, combining 4-fold complementary masked-patch top-decile frame reconstruction error with `LedoitWolf`-whitened subspace local Mahalanobis `kNN` (`oof_chunk_conformal` `window_s=2.0, hop_s=1.0`, `allow_pickle=False` `.npz` bundles, and `monitor_stream()` window-mismatch protection).

```bash
python scripts/train_dcase_gpu.py \
    --data data/dcase2023 \
    --machines fan valve bearing \
    --seeds 0 1 2 \
    --streaming-window-s 2.0 \
    --out results/dcase2023_convnext_gpu.json
```

**Archived GPU run (`results/dcase2023_convnext_gpu.json`, `NVIDIA L40S`, seeds `0, 1, 2`, `25` epochs)**: mean ± sample std across seeds as stored in the receipt.

| Machine | Fullband `AUC_src` / `AUC_tgt` / `pAUC` | Speech-Dropped `AUC_src` / `AUC_tgt` / `pAUC` |
|---|---:|---:|
| `fan` | 0.3235 ± 0.0044 / 0.4669 ± 0.009 / 0.507 ± 0.004 | 0.4325 ± 0.0057 / 0.4557 ± 0.0161 / 0.513 ± 0.0038 |
| `valve` | 0.6321 ± 0.0064 / 0.6429 ± 0.002 / 0.5439 ± 0.0085 | 0.7348 ± 0.0092 / 0.7769 ± 0.0074 / 0.5477 ± 0.0051 |
| `bearing` | 0.6269 ± 0.0061 / 0.4967 ± 0.0036 / 0.5179 ± 0.0 | 0.4419 ± 0.0051 / 0.4556 ± 0.0041 / 0.5019 ± 0.0016 |

Harmonic mean across the nine metrics: fullband **`0.5078 ± 0.002`** (per seed `0.51`, `0.5075`, `0.5061`), speech-band dropped **`0.5178 ± 0.002`** (per seed `0.5157`, `0.518`, `0.5196`). Both are below the best CPU baselines above (`autoencoder` `0.5617` fullband, `gaussian` `0.5449` dropped).

### Cross-Modal Pipetting Cavitation & Stepper-Stall Interlock (`community_extensions/cross_modal_interlock.py`, Issue #37)

`CrossModalInterlockDetector` strips `[300, 3400] Hz` (`raw_audio_saved=False`) and monitors step-synchronized aspirate/dispense windows across low-band stepper stall (`[60, 260] Hz`) and high-band meniscus air-break cavitation (`[3600, 7800] Hz`).

- **Pure-tone caveat**: The `1.0000` fault F1 (`0.0000` false-alarm rate, vs `0.6486` F1 and `1.0000` speech false-alarm rate for `SpeechUnfilteredRMSDetector`) holds **only** for the legacy synthetic pure-tone distractor confined strictly inside `[380, 3150] Hz`, until physical pipetting + real-speech recordings are benchmarked. `RHEOLOGY_PRIORS` are heuristic synthetic simulation constants.
- **Broadband voiced + fricative speech & harmonic rejection**: Real speech includes `85–255 Hz` glottal pitch harmonics (`1/h` up to `7.8 kHz`) and `4–8 kHz` sibilants (`/s/`, `/sh/`). `speech_rejection_mode="harmonic_onset_aware"` uses interharmonic comb-valley floor estimation in `[3600, 7800] Hz`, cross-band `F0` cogging-vs-voice notching in `[60, 260] Hz`, and sustained stroke percentiles (`52` speech-overlapped fault-free clips, `44` active transfers, `48` fault clips):

| Speech Level | Reference | `bandstop_only` False-Halt Rate (All / Active Speech) | `bandstop_only` Fault F1 | `harmonic_onset_aware` False-Halt Rate (All / Active Speech) | `harmonic_onset_aware` Fault F1 |
|---:|---|---:|---:|---:|---:|
| `0 dB` | vs clip RMS | `0.6731` (`0.7955`) | `0.7328` | **`0.0000` (`0.0000`)** | **`0.9787`** |
| `-10 dB` | vs clip RMS | `0.0000` (`0.0000`) | `1.0000` | **`0.0000` (`0.0000`)** | **`1.0000`** |
| `-20 dB` | vs clip RMS | `0.0000` (`0.0000`) | `1.0000` | **`0.0000` (`0.0000`)** | **`1.0000`** |
| `-30 dB` | vs clip RMS | `0.0000` (`0.0000`) | `1.0000` | **`0.0000` (`0.0000`)** | **`1.0000`** |
| `0 dB` | vs room-conversation RMS (`+17.6 dB`) | `0.8462` (`1.0000`) | `0.6857` | `0.4808` (`0.5682`) | `0.6727` |
| `-10 dB` | vs room-conversation RMS (`+7.6 dB`) | `0.8462` (`1.0000`) | `0.6857` | `0.3846` (`0.4545`) | `0.7748` |
| `-20 dB` | vs room-conversation RMS (`-2.4 dB`) | `0.3654` (`0.4318`) | `0.8348` | **`0.0000` (`0.0000`)** | **`1.0000`** |
| `-30 dB` | vs room-conversation RMS (`-12.4 dB`) | `0.0000` (`0.0000`) | `1.0000` | **`0.0000` (`0.0000`)** | **`1.0000`** |

Local 16 kHz real speech WAVs (e.g., LibriSpeech `CC-BY-4.0`) can be mixed directly via `run_benchmark(speech_dir="path/to/wavs")`.

### Domain-Wise kNN and Frozen-Encoder Embeddings (`acoustic/domain_knn.py`, `acoustic/embedding_knn.py`, Issue #44)

`domain_knn_scores` keeps one kNN memory bank per domain (`_source_` / `_target_` from the DCASE file name), divides each bank's mean kNN distance by the local kNN density of the matched bank members, and scores a clip as the minimum over domains, so the `10` target training clips are not drowned out by the `990` source clips. With one pooled bank and no density term it reproduces the committed `knn` detector. `chunk_streaming_false_alarms` calibrates a threshold on clip-grouped out-of-fold `2 s` chunks and reports false alarms per hour. `EmbeddingKNNDetector` / `BEATsKNNDetector` apply the `[300, 3400] Hz` pre-STFT notch to the waveform before a frozen encoder and record the retained band; BEATs needs `torch`, a local checkpoint and the upstream `BEATs.py`. Only the log-mel arm has been run; no BEATs numbers are committed yet.

**Log-mel arm (`results/dcase2023_domain_knn.json`, mean+std clip vectors, `k=5`, 1 CPU thread, 1,000 bootstrap resamples stratified by domain x label)**. The `pooled` arm reproduces every committed `knn` row in `results/dcase2023_cpu.json` to 4 decimals (checked by `tests/test_domain_knn_receipt.py`). Valve streaming uses the `oof_chunk_conformal` threshold over `9,000` out-of-fold `2 s` chunks (`q=0.99`).

| Arm | Fullband H-mean [95% CI] | Speech-Dropped H-mean [95% CI] | Target AUC < 0.5 (Full / Drop) | Valve False Alarms / Hour (Full / Drop) |
|---|---:|---:|---|---:|
| `pooled` | 0.5025 [0.4613, 0.5371] | 0.4947 [0.4507, 0.5316] | fan, valve / fan, valve, bearing | 18.0 / 25.2 |
| `domain_raw` | 0.5019 [0.4607, 0.5363] | 0.4915 [0.4467, 0.5285] | fan, valve / fan, valve, bearing | 18.0 / 25.2 |
| `domain_density` | 0.5132 [0.4695, 0.5447] | 0.5015 [0.4582, 0.5331] | fan / fan, bearing | 36.0 / 7.2 |

Outcome: inconclusive, not a positive result. `domain_density` raises the harmonic mean by about `0.01` in both modes, but its speech-dropped CI lower bound (`0.4582`) is below the pooled `knn` value `0.4947`, and both CIs overlap the pooled arm. Valve is the only machine whose target AUC moves above chance (`0.4520 -> 0.5248` fullband, `0.4704 -> 0.5436` speech-dropped), so the kill criterion of issue #50 is not met either. Fan target AUC stays below chance in every arm (`0.4272` / `0.4240`), and bearing speech-dropped target AUC falls (`0.4628 -> 0.4480`). All arms remain below the best CPU baselines (`autoencoder` `0.5617` fullband, `gaussian` `0.5449` dropped). Speech-dropped valve false alarms drop from `25.2` to `7.2` per hour (`2 / 900` chunks, vs `gaussian` `43.2`), but fullband valve false alarms double (`18.0 -> 36.0`).

```bash
python scripts/benchmark_domain_knn.py --data data/dcase2023 --out results/dcase2023_domain_knn.json
python scripts/extract_beats_embeddings.py --encoder beats --checkpoint BEATs_iter3_AS2M.pt --device cuda \
    --chunk-machines valve --out data/embeddings/beats_iter3
python scripts/benchmark_domain_knn.py --embeddings data/embeddings/beats_iter3 --out results/dcase2023_beats_domain_knn.json
```

### Fan Below-Chance Diagnostics (`results/dcase2023_fan_diagnostics.json`, Issue #49)

`scripts/diagnose_fan.py` breaks down fan on the DCASE 2023 Task 2 development set (`1,000` train and `200` test clips) by mel band, by the `m-n` attribute in the file names, and by ConvNeXt branch.

- **Band.** The separable fan evidence is low frequency. In fullband mode the best single band for source AUC is band `10` (`372.3` Hz, `0.8488`), and bands `3`-`11` (`86.3`-`458.7` Hz) reach `>= 0.60`. Under the speech-band drop, the best retained band is band `4` (`149.7` Hz, `0.79`), and retained bands `3`-`6` (`86.3`-`254.5` Hz) and `54`-`57` (`4979.5`-`6194.4` Hz) reach `>= 0.60`. The positive and negative score directions are chosen on the test labels, so these per-band values are optimistic upper bounds. The label-free absolute-deviation score peaks at band `55` (`5437.4` Hz, `0.6016`). Because a retained band reaches fan source AUC `0.79`, above the `0.60` success threshold, the kill criterion (no retained band above `0.55`) is not met.
- **Attribute.** The inversion is concentrated in one source attribute. Fullband pooled-kNN AUC within attribute is `0.5655` for `m-n=W` but `0.1631` for `m-n=X`; speech-dropped it is `0.5258` and `0.3156`. Restricting each clip's kNN bank to clips with the same attribute leaves the source AUC unchanged (`0.4036` fullband, `0.4832` speech-dropped), so the below-chance ranking is not caused by cross-attribute neighbours.
- **ConvNeXt branch (1-epoch CPU probe, fan fullband, seed `0`).** Fused source AUC is `0.3052` with both branches, `0.4980` with the instance-normalized branch only, and `0.2620` with the global-normalized branch only. The inversion follows the global-normalized branch, not the per-clip instance-normalized branch. This is a short probe, not the `25`-epoch, 3-seed GPU training behind `results/dcase2023_convnext_gpu.json`.
- **Low-band re-score.** Scoring with the mean signed z-score of clip-mean log-mel energy over retained bands `0`-`6` (`[0, 255]` Hz) on the speech-dropped front end gives fan `auc_source` `0.6832`, `auc_target` `0.8304`, `pauc` `0.5532`. Used for all three machines the harmonic mean is `0.5331`, below the committed best speech-dropped `0.5449`; used for fan only, with `gaussian` kept for valve and bearing, it is `0.6030`. The band block and the upward direction were identified on the same fan test clips, so this is not a held-out result, and the feature is not wired into the detectors.

```bash
python scripts/diagnose_fan.py --data data/dcase2023 --out results/dcase2023_fan_diagnostics.json
python scripts/diagnose_fan.py --data data/dcase2023 --convnext-epochs 1 --threads 2 --out results/dcase2023_fan_diagnostics.json
```

### Instrument Controller Event-to-Acoustic Alignment Pipeline (`acoustic/instrument_log_pipeline.py`)

`InstrumentLogAcousticPipeline` synchronizes discrete benchtop and beamline controller telemetry with continuous `16 kHz` machine audio for regime-conditioned anomaly monitoring while enforcing fail-closed provenance and pre-feature speech privacy:

- **Multi-Schema Controller Log Ingestion (`ingest_instrument_logs`)**: Parses **DCASE 2023 Task 2** (`zenodo.org/records/7882613` / `7830345`, `CC-BY-4.0`) attribute CSVs and clip filenames, **Brookhaven `Bluesky` `RunEngine`** (`BSD-3-Clause`) `start -> descriptor -> event -> stop` JSONL streams, and **`PlateShuttle`** (`10.5281/zenodo.15357369`, `MIT`, `bioinfo-tsukuba/PlateShuttle`) device operation logs (`timestamp`, `device`, `operation`, `duration_s`, `status`).
- **Fail-Closed Provenance & License Gate (`verify_provenance_license`)**: Rejects missing, `UNASSERTED`, or unrecognized SPDX licenses unconditionally and blocks non-commercial (`-NC` / `-ND`) datasets when `commercial_only=True`.
- **Causal Streaming Window Alignment (`CausalAcousticWindowAligner`)**: Slices `16 kHz` audio into strictly causal `(window_s=2.0, hop_s=0.5)` windows (`[t - 2.0, t]`) and aligns active `duty_cycle_or_rpm` setpoints and `fault_flag` states with zero future lookahead beyond `window_end_s`.
- **Pre-Feature Voice/Speech Redaction Gate (`VoiceRedactionGate`)**: Drops (`mode="drop"`) or sample-exact zero-masks (`mode="mask"`) windows overlapping explicit VAD `speech_intervals_s`, controller `speech_detected=True` flags, or unannotated room speech detected by a spectral `[300, 3400] Hz` voice-band energy and harmonicity fallback **before** `log_mel()` feature extraction, emitting `VoiceRedactionAuditReport` (`redacted_window_count`, `redacted_duration_s`).
- **Regime Conditioning & Machine-Disjoint Splits (`RegimeContextNormalizer`, `split_by_machine_id`)**: Concatenates `[300, 3400] Hz`-excised `log_mel` features (`raw_audio_kept=False`) with train-fitted `machine_type` one-hot and normalized `duty_cycle_or_rpm` context, and partitions `train`/`val`/`test` with zero `machine_id` overlap while holding out target-domain machines and unseen fault regimes.

```bash
python scripts/fetch_instrument_logs.py --list
python scripts/fetch_instrument_logs.py --source all --offline-fixture --out data/instrument_logs
python -m acoustic.instrument_log_pipeline --synth-demo --out-json results/instrument_pipeline_check.json
python -m acoustic.instrument_log_pipeline --log data/instrument_logs/bluesky_runengine/bluesky_runengine_events.jsonl --wav path/to/step.wav --redaction-mode drop
```

### Privacy & Audio Event Ledger (`acoustic/record.py`)

- Raw audio is not stored (`raw_audio_kept=False`, `raw_audio_saved=False`).
- `--speech-band drop` applies a pre-STFT `[300, 3400] Hz` spectral notch and drops every mel filter whose Hann-skirted support `[lo_hz - 2*df, hi_hz + 2*df]` overlaps `(300, 3400) Hz`, retaining `retained_mel_bands_hz(drop_speech_band=True) == [[0, 255], [3464, 8000]]` (`>= 60 dB` speech-fundamental attenuation).
- A contact microphone or accelerometer mounted directly on the instrument reduces airborne speech pickup by `> 20 dB` compared to a room microphone. Tell people in the room whenever instruments are monitored.

```json
{"schema": "lab-ears/audio-event/v1", "protocol_id": "pcr-setup-v2", "step": 4,
 "instrument_id": "centrifuge-01", "start_utc": "2026-11-18T09:58:12.031Z", "duration_s": 10.0,
 "sample_rate_hz": 16000, "source_sample_rate_hz": 16000, "mic": "contact", "detector": "gaussian",
 "score": 12.5, "threshold": 10.0, "flagged": true, "features_path": null,
 "speech_band_dropped": true, "raw_audio_kept": false, "raw_audio_saved": false,
 "retained_bands_hz": [[0, 255], [3464, 8000]], "notes": ""}
```

## Datasets

| Dataset | Registry ID | Channel / Year | What | License (`commercial_use_ok`) |
|---|---|---|---|---|
| [Wet Lab Protocols (WLP)](https://github.com/chaitanya2334/WLP-Dataset) | *(pinned baseline)* | `protocol_text` (2018) | 622 protocols annotated with actions, reagents, amounts, links | `MIT` (`True`) |
| [LAB-Bench ProtocolQA](https://huggingface.co/datasets/futurehouse/lab-bench) | `lab_bench_protocolqa` | `protocol_text` (2024) | Wet-lab biology protocol troubleshooting & parameter QA | `CC-BY-SA-4.0` (`True`) |
| [ChemBench](https://huggingface.co/datasets/jablonkagroup/ChemBench) | `chembench` | `protocol_text` (2026) | Chemical synthesis, stoichiometry, analytical procedures & lab safety | `MIT` (`True`) |
| [BioProBench](https://huggingface.co/datasets/BioProBench/BioProBench) | `bioprobench` | `protocol_text` (2026) | 22,413 wet-lab protocols across PQA, step ordering, error correction & generation | `CC-BY-NC-4.0` (`False`, **non-commercial**) |
| [BioProt (BioPlanner)](https://github.com/bioplanner/bioplanner) | `bioplanner_bioprot` | `protocol_text` (2024) | `protocols.io` procedures paired with executable planning pseudocode | `NOASSERTION` (`False`, check before use) |
| [ProtoAct (BioP2E)](https://github.com/gjm112233/ProtoAct) | `protoact_biop2e` | `protocol_text` (2026) | Cell-culture SOPs aligned to state-aware robot action sequences | `NOASSERTION` (`False`, check before use) |
| [protocols.io](https://www.protocols.io/) | - | `protocol_text` | Large open protocol repository | Per protocol, often `CC-BY-4.0` |
| [DCASE 2023 Task 2 dev](https://zenodo.org/records/7882613) | *(CPU baseline)* | `machine_audio` (2023) | Normal and anomalous 16 kHz machine sounds, 7 machine types, domain shift | `CC-BY-4.0` (`True`) |
| [DCASE 2024 Task 2 dev](https://zenodo.org/records/10902294) | `dcase2024_task2_dev` | `machine_audio` (2024) | First-shot 16 kHz ASD across 7 machines with hidden operational attributes | `CC-BY-NC-SA-4.0` (`False`, **non-commercial**) |
| [DCASE 2025 Task 2 dev](https://zenodo.org/records/15097779) | `dcase2025_task2_dev` | `machine_audio` (2025) | First-shot 16 kHz 10-12 s ASD across 7 machines + supplemental clean/noise clips | `CC-BY-NC-SA-4.0` (`False`, **non-commercial**) |
| [DCASE 2026 Task 2 dev](https://zenodo.org/records/19336329) | `dcase2026_task2_dev` | `machine_audio` (2026) | Noise-aware two-channel 16 kHz near/far-field machine ASD | `CC-BY-NC-SA-4.0` (`False`, **non-commercial**) |
| [IMAD-DS (2024)](https://zenodo.org/records/12665499) | `imad_ds_2024` | `machine_audio` (2024) | 16 kHz analog mic + 6.7 kHz IMU on wafer-handling robotic arm & brushless motor | `CC-BY-SA-4.0` (`True`) |
| [MIMII](https://zenodo.org/records/3384388) | `mimii` | `machine_audio` (2019) | 8-channel 16 kHz pump, fan, valve & slide-rail sounds at `-6`, `0`, `+6 dB` SNR | `CC-BY-SA-4.0` (`True`) |
| [MIMII DG](https://zenodo.org/records/6529888) | `mimii_dg` | `machine_audio` (2022) | 16 kHz domain-generalization sounds across bearing, fan, gearbox, slider & valve | `CC-BY-NC-SA-4.0` (`False`, **non-commercial**) |
| [ToyADMOS2](https://zenodo.org/records/4580270) | `toyadmos2` | `machine_audio` (2021) | 48 kHz multi-mic miniature-machine operating sounds under domain shift | `LicenseRef-ToyADMOS2-NC` (`False`, **non-commercial**) |
| [LibriSpeech](https://www.openslr.org/12) | - | speech ASR | ~1000 h read English speech for ASR | `CC-BY-4.0` |
| [Common Voice](https://commonvoice.mozilla.org/) | - | speech ASR | Crowd-sourced multilingual speech | `CC0-1.0` |

Licenses marked **non-commercial** (`commercial_use_ok=False`) are fine for research benchmarks but blocked when `--require-commercial-ok` is enabled.

### On-Demand Open Dataset Registry & Loaders (`acoustic/open_datasets.py`)

```bash
python scripts/fetch_open_datasets.py --list --min-year 2024
python scripts/fetch_open_datasets.py --verify-urls
python scripts/fetch_open_datasets.py --dataset lab_bench_protocolqa --require-commercial-ok
python scripts/fetch_open_datasets.py --dataset mimii --machines pump --snr-db 0 --require-commercial-ok
python scripts/fetch_open_datasets.py --dataset dcase2025_task2_dev --machines fan valve
```

## Open-source repos

Stars as of 2026-11-18.

| Repo | What | Stars | License |
|---|---|---:|---|
| [openai/whisper](https://github.com/openai/whisper) | Robust Speech Recognition via Large-Scale Weak Supervision | 112,989 | MIT |
| [ggml-org/whisper.cpp](https://github.com/ggml-org/whisper.cpp) | Port of OpenAI's Whisper model in C/C++ | 55,281 | MIT |
| [explosion/spaCy](https://github.com/explosion/spaCy) | Industrial-strength Natural Language Processing (NLP) in Python | 34,068 | MIT |
| [SYSTRAN/faster-whisper](https://github.com/SYSTRAN/faster-whisper) | Faster Whisper transcription with CTranslate2 | 26,845 | MIT |
| [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Speech-to-text, text-to-speech, speaker diarization, speech enhancement, source... | 16,020 | Apache-2.0 |
| [huggingface/distil-whisper](https://github.com/huggingface/distil-whisper) | Distilled variant of Whisper for speech recognition. 6x faster, 50% smaller, within 1%... | 4,117 | MIT |
| [Future-House/LAB-Bench](https://github.com/Future-House/LAB-Bench) | Evaluation dataset for AI systems intended to benchmark capabilities foundational to... | 136 | CC-BY-SA-4.0 |
| [YuyangSunshine/bioprobench](https://github.com/YuyangSunshine/bioprobench) | Code and data for BioProBench | 73 | custom (see repo) |
| [bioplanner/bioplanner](https://github.com/bioplanner/bioplanner) | Data from the BioPlanner paper | 30 | no license file |
| [chaitanya2334/WLP-Dataset](https://github.com/chaitanya2334/WLP-Dataset) | - | 17 | MIT |

## Papers

| Paper | Venue | Link |
|---|---|---|
| Robust Speech Recognition via Large-Scale Weak Supervision | ICML 2023 | [arXiv:2212.04356](https://arxiv.org/abs/2212.04356) |
| Distil-Whisper: Robust Knowledge Distillation via Large-Scale Pseudo Labelling | arXiv 2023 | [arXiv:2311.00430](https://arxiv.org/abs/2311.00430) |
| An Annotated Corpus for Machine Reading of Instructions in Wet Lab Protocols | NAACL 2018 | [arXiv:1805.00195](https://arxiv.org/abs/1805.00195) |
| BioPlanner: Automatic Evaluation of LLMs on Protocol Planning in Biology | EMNLP 2023 | [arXiv:2310.10632](https://arxiv.org/abs/2310.10632) |
| LAB-Bench: Measuring Capabilities of Language Models for Biology Research | arXiv 2024 | [arXiv:2407.10362](https://arxiv.org/abs/2407.10362) |
| BioProBench: A Corpus and Benchmark for Biological Protocol Reasoning in Autonomous Science | ICML 2026 | [arXiv:2505.07889](https://arxiv.org/abs/2505.07889) |

## Conferences and workshops

- [Interspeech 2026](https://www.interspeech2026.org/)
- [ACL 2026](https://2026.aclweb.org/)
- [NeurIPS (main track, Datasets and Benchmarks, workshops)](https://neurips.cc/)
- [AI for Science workshop series (NeurIPS / ICML / ICLR)](https://ai4sciencecommunity.github.io/)
- [SLAS - Society for Laboratory Automation and Screening](https://www.slas.org/)

## Progress

Recent results, newest first. Date = first arXiv version; each line is a short summary of the abstract.

| Date | Paper | In one line |
|---|---|---|
| 2026-10-23 | [BenchBench-Cloning: Evaluating Molecular Cloning Design and Protocol Development](https://arxiv.org/abs/2610.33355) | BenchBench-Cloning: 65 molecular cloning tasks grounded in sequence records, lab notebooks and published studies. |
| 2026-08-24 | [BenchBench-Protocol: Evaluating Real-World Wet-Lab Protocol Reasoning and Modification](https://arxiv.org/abs/2608.23898) | BenchBench-Protocol: 149 protocol-modification tasks recovered from real changes scientists made to published protocols. |
| 2026-08-03 | [ProtoAct: Turning Wet-Lab Protocols into Embodied Robotic Actions](https://arxiv.org/abs/2608.01690) | ProtoAct: turns free-form wet-lab protocols into state-aware robot action sequences. |
| 2025-05-11 | [BioProBench: A Corpus and Benchmark for Biological Protocol Reasoning in Autonomous Science](https://arxiv.org/abs/2505.07889) | BioProBench: 22,413 human-written protocols and 523,784 task instances; models do well on comprehension but drop on deep reasoning, quantities and safety. |

## System Profile: Object · Data · Model · Training · History · Unique Properties

`lab-ears` is part of the [Robot AI Auto-Lab (`auto-lab`)](https://github.com/yaniguan/auto-lab) ecosystem ([Project Studio](https://yaniguan.github.io/auto-lab/)) at **Layer `L2 · Auditory & Protocol Sensory Cortex`**.

- **Object**: Sensory ingestion layer that extracts and normalizes quantitative parameters (`Amount`, `Temperature`, `Time`, `Speed`, plus optional `Concentration`) from wet-lab protocol prose and monitors benchtop machine audio for unsupervised acoustic anomalies and cross-modal pipetting faults with fail-closed speech-band privacy filtering.
- **Data**: Wet Lab Protocols (WLP) 622-protocol BRAT corpus (`374` `train`, `123` `dev`, `125` `test`, MIT, pinned at `1f51ae6e620a5aa3590acf725713f430783f56d7`); DCASE 2023 Task 2 `16 kHz` machine audio (`fan`, `valve`, `bearing`, CC BY 4.0, Zenodo `7882613`); 12 typed open sensory datasets (`OPEN_SENSORY_DATASETS`); and `lab-ears/audio-event/v1` JSONL ledger schema.
- **Model**: Stdlib regex span extractor (`demo/parse_protocol.py`) + zero-leakage Passive-Aggressive (`PA-II`) linear-chain 17-state `BIOES` sequence tagger (`protocol/learned_tagger.py`) with canonical unit normalization (`parse_quantities`) and 1-to-1 bipartite overlap scoring; 64-bin HTK log-mel frontend (pre-STFT `[300, 3400] Hz` notch + Hann-skirt mel exclusion retaining `[[0, 255], [3464, 8000]] Hz`) paired with `GaussianDetector`, `KNNDetector(k=5)`, `AutoencoderDetector`, and `CrossModalInterlockDetector` (`bandstop_only` & `harmonic_onset_aware`).
- **Training**: Zero-leakage structured PA-II training strictly on `WLP/train` with dev-only hyperparameter selection (`0.8761` exact / `0.8974` overlap held-out `test` micro-F1 vs `0.8502` / `0.8798` for regex); one-class normal-only fitting (`1,000` clips/machine) on DCASE 2023 (`0.5617` fullband / `0.5449` speech-dropped best harmonic mean) plus window-matched 20-fold `oof_chunk_conformal` streaming calibration (`0.0133` Gaussian and `0.0078` kNN chunk FPR on `valve` at `q=0.99`).
- **Unique Properties**: Zero external runtime dependencies for `demo/parse_protocol.py` and `protocol/learned_tagger.py` (stdlib fallback), `< 7 ms` median single-thread CPU latency per `10 s` clip (`< 0.8 ms` per `2 s` streaming chunk), non-pickle `.npz`/`.json.gz` model persistence, fail-closed `autolab-wire/v1` privacy checking, and 15 Lean 4.36.0 machine-checked privacy & interlock theorems (`lean/LabEarsLean.lean`).

Full technical specification: [`docs/ARCHITECTURE_AND_HISTORY.md`](docs/ARCHITECTURE_AND_HISTORY.md).

## 15-Repository Auto-Lab Wire Contract (`autolab-wire/v1`)

`autolab_wire.py` exposes `process_packet(packet: dict) -> dict` (`REPO_ID = "lab-ears"`, `LAYER = "L2"`) as the sensory entry node of the 15-repository Auto-Lab closed loop:

- **Upstream / Entry Inputs**: Free-form `goal_text`, default `retained_bands_hz` derived directly from `acoustic.features.retained_mel_bands_hz(drop_speech_band=True)` (`[[0, 255], [3464, 8000]]`), `sample_rate_hz` (`16000`), `window_skirt_hz` (`0.0`), `raw_audio_saved` / `raw_audio_kept` (`False`), and optional `audio_events` (`lab-ears/audio-event/v1`) or `interlock_decision` (`InterlockDecision`). Halted upstream packets (`halted=True`) short-circuit unchanged.
- **Fail-Closed L2 Guardrails (`full_skirt_speech_band_drop`, `cross_modal_cavitation_or_stall_interlock`, `calibrated_anomaly_threshold`)**: Requires every attached `AudioEvent` or `InterlockDecision` record to explicitly declare `speech_band_dropped`, `raw_audio_saved` (or `raw_audio_kept`), and `retained_bands_hz`—halting missing or violating records with `halt_reason = "L2_SPEECH_PRIVACY_BLOCK"` and naming the missing field(s) in `trace[-1]["summary"]`. Propagates active cavitation/stall halts (`"L2_CAVITATION_INTERLOCK_HALT"`) and calibrated anomaly flags (`"L2_ACOUSTIC_ANOMALY_HALT"`). When `defaults_applied` is non-empty, sets trace status to `"WARN"` and emits `"defaults_only": True` whenever `goal_text` contains zero parsed quantities.
- **Downstream Handoff (`lab-ears -> lab-ask-why, stepbot`)**: Emits `parsed_spans`, `defaults_only`, `acoustic_telemetry`, `speech_band_dropped`, `trace`, and `bottom_reasoning_traces` across the 15-repository stack (`lab-ears` `L2` -> `lab-ask-why`, `lab-decide` `L6` -> `lab-automation-atlas`, `buy-or-make`, `labshift` `L5` -> `lab-rehearsal`, `lab-verify` `L4` -> `stepbot`, `lab-hands` `L1` -> `lab-feet` `L0` -> `lab-attrib` `L4` -> `twinstep`, `labfill`, `labbench-posttrain` `L3`).

## Repository Layout

```text
lab-ears/
├── .github/workflows/
│   └── demo.yml                  # CI: stdlib tests, WLP output.txt diff gate, acoustic pytest, Lean 4.36.0 build + axioms
├── acoustic/
│   ├── __init__.py               # Public acoustic anomaly & streaming monitoring exports
│   ├── detect.py                 # Gaussian, kNN, Autoencoder, window-matched OOF chunk calibration & safe bundles
│   ├── evaluate.py               # Single-thread DCASE 2023 Task 2 offline & causal streaming benchmark runner
│   ├── features.py               # Dtype-aware WAV loader, pre-STFT notch + Hann-skirt log-mel, chunk slicer
│   ├── fetch_dcase2023.py        # Timeout + MD5 + Zip-Slip-guarded Zenodo downloader
│   ├── instrument_log_pipeline.py # Causal controller-log aligner, VoiceRedactionGate & machine-disjoint splits
│   ├── monitor.py                # CLI/API emitting calibrated AudioEvent JSONL lines with window-mismatch guard
│   ├── open_datasets.py          # Typed 2024-2026+ OpenSensoryDataset registry & WAV/JSONL loaders
│   ├── record.py                 # Validated lab-ears/audio-event/v1 ledger schema
│   ├── requirements.txt          # numpy, scipy, scikit-learn, threadpoolctl, pytest
│   └── spectral_convnext.py      # Privacy-safe multi-res STFT + 2D ConvNeXt masked-patch + Mahalanobis kNN detector
├── community_extensions/
│   └── cross_modal_interlock.py  # Voice-stripped cavitation/stall interlock & harmonic comb-valley speech rejection
├── demo/
│   ├── parse_protocol.py         # Zero-dependency regex extractor, unit normalizer & BRAT scorer
│   └── output.txt                # Verified WLP test-split regex metrics (125 protocols)
├── docs/
│   └── ARCHITECTURE_AND_HISTORY.md
├── lean/
│   ├── LabEarsLean.lean          # Lean 4.36.0 voice-privacy, Nyquist, outward-rounding & interlock proofs
│   └── README.md                 # Proof inventory & broadband speech false-halt characterization
├── protocol/
│   ├── __init__.py               # Public sequence-labeling exports
│   ├── learned_tagger.py         # Zero-leakage PA-II linear-chain BIOES span tagger & external transfer runner
│   └── neural_tagger.py          # Pretrained SciBERT + first-piece pooling + 17-state BIOES CRF tagger
├── results/
│   ├── dcase2023_cpu.json        # Single-thread CPU DCASE 2023 offline & 2.0 s streaming evaluation
│   └── wlp_learned_vs_rules.json # Per-split & pooled 622-protocol WLP + BioProBench/BioPlanner benchmark
├── scripts/
│   ├── fetch_instrument_logs.py  # SHA-256 + license-gated DCASE 2023, PlateShuttle & Bluesky log manifest CLI
│   ├── fetch_open_datasets.py    # On-demand MD5 + Zip-Slip-guarded open dataset downloader
│   ├── train_dcase_gpu.py        # 3-seed GPU runner for MultiResSpectralConvNeXtDetector on DCASE 2023
│   ├── train_wlp_gpu.py          # 3-seed zero-leakage GPU runner for TransformerBioesCrfTagger on WLP
│   └── verify_lean_axioms.py     # Lean 4 lake build + #print axioms verifier
├── tests/
│   ├── test_acoustic.py          # Unit tests for acoustic features, detectors, bundles & 2 s streaming FPR
│   ├── test_autolab_wire.py      # Unit tests for fail-closed autolab-wire/v1 privacy gate & WARN defaults
│   ├── test_community_extensions.py
│   ├── test_instrument_log_pipeline.py    # Unit tests for 3 log schemas, causal alignment, redaction & disjoint splits
│   ├── test_learned_tagger.py    # Unit & benchmark-drift tests for LinearChainSpanTagger & committed JSONs
│   ├── test_neural_tagger_and_convnext.py # Unit tests for 17-state BIOES CRF, multi-res speech zeroing & smoke runs
│   ├── test_open_datasets_2026.py
│   └── test_parse_protocol.py    # Offline unit tests for protocol span extraction & normalization
├── autolab_wire.py               # L2 autolab-wire/v1 node (protocol spans + fail-closed speech-band gate)
├── LICENSE                       # MIT License
├── pyproject.toml                # Pytest configuration
├── README.md                     # Overview, benchmarks, curated datasets, repos, and papers
└── requirements.txt              # Standard library only for protocol parser & learned tagger
```

## Contributing

Found a broken link or a missing dataset, repo or paper? Open an issue or a pull request.

## License

Code in this repo: MIT. Listed datasets, repos and papers keep their own licenses.
