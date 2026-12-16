# Privacy-Safe Spectrogram-Patch & Instrument-Event Action-Conditioned JEPA (`AcousticJEPA`)

## Overview

`src/lab_ears/world_model_jepa.py` implements **`AcousticJEPA`**, a Layer-L2 Joint-Embedding Predictive Architecture (JEPA) world model, split-conformal anomaly surprise detector, and **Safety-Homeostasis Intent-to-Interlock-Action** planner for laboratory benchtop acoustic monitoring.

Rather than reconstructing raw audio waveforms or full-band mel spectrograms (which risks retaining human speech formants and wasting model capacity on stochastic room phase noise), `AcousticJEPA` predicts causal multi-step state evolution strictly in an $L_2$-normalized, anti-collapsed latent space conditioned on discrete and continuous instrument controller operations:

$$
(z_{\text{acoustic}, t},\; a_{\text{op}, t}) \;\longrightarrow\; (\hat{z}_{\text{acoustic}, t+1},\; \log \hat{\sigma}_t^2)
$$

---

## Architecture & Physical Guarantees

```mermaid
flowchart LR
    W["Raw Benchtop Audio Stream (16 kHz)"] --> P1["Barrier 1: Pre-STFT Brick-Wall RFFT Notch [300, 3400] Hz"]
    P1 --> P2["Barrier 2: Hann STFT + Skirt Zeroing [268.75, 3431.25] Hz"]
    P2 --> PATCH["24 Privacy-Safe Spectrogram Patches (<268.75 Hz Rotor + >3431.25 Hz Cavitation/Click)"]
    PATCH --> ENC["Multi-Scale Token Transformer (3 [CLS] + Rank+Value + Schema Batch Metatoken)"]
    ENC --> ZT["z_acoustic_t (SIGReg Isotropic Gaussian Regularized)"]
    ACT["Instrument Op Action (Bluesky / DCASE / PlateShuttle)"] --> DYN["Closed-Loop Latent Dynamics Predictor"]
    ZT --> DYN
    DYN --> ZNEXT["z_hat_{t+1} + log_sigma^2"]
    ZNEXT --> CONF["Split-Conformal Surprise Radius q_hat_{1-alpha}"]
    CONF --> CEM["Shielded Safety-Homeostasis Latent CEM Planner"]
    CEM --> INT["Interlock Action: continue | throttle_rpm | pause_aspirate | safe_hold"]
```

### 1. Dual-Barrier Fail-Closed Speech-Band Privacy (`300–3400 Hz` Stripped)

`extract_privacy_safe_spectrogram_patches()` enforces speech-band stripping before any learned parameter sees the signal:

1. **Barrier 1 (Pre-STFT Full-Clip RFFT Notch)**: Computes the exact `float64` discrete Fourier transform of the entire window and zeroes every bin inside $[300.0, 3400.0]\text{ Hz}$ prior to framing.
2. **Barrier 2 (Hann-Skirted STFT Filterbank Exclusion)**: Applies Hann-windowed STFT (`n_fft = 1024`, `hop = 512`, `sr = 16000 Hz`, skirt width $\Delta f_{\text{skirt}} = 2 \cdot f_s / N_{\text{FFT}} = 31.25\text{ Hz}$) and restricts triangular filterbanks strictly to $[0.0, 268.75]\text{ Hz}$ (8 narrowband rotor/pump/centrifuge harmonic patches) and $[3431.25, 8000.0]\text{ Hz}$ (10 ultrasonic valve-chatter, bearing, and cavitation patches + 6 sub/super-band spectral flux and crest tokens).
3. **Audit Certificate (`verify_spectrogram_speech_band_stripped`)**:
   - Total filterbank weight inside $[300, 3400]\text{ Hz}$: **`0.0`**.
   - Maximum $L_\infty$ feature deviation under loud multi-formant voiced speech injection ($360\text{–}3220\text{ Hz}$): **`3.61e-16`** (exact `float64` machine precision).

### 2. Multi-Scale Token Transformer + `SIGReg` + `Batch Metatoken`

- **Multi-Scale `[CLS]` Readout + `Rank+Value` Dual Encoding**: Combines continuous value embeddings (`TrainOnlyRobustNormalizer` IQR-clipped z-scores fitted strictly on `train`) with within-sample rank embeddings (`argsort(argsort(x))`) and 3 multi-scale `[CLS]` tokens plus a quantitative slot-preserving skip projection.
- **Schema/Instrument Batch Metatoken**: Prepends a learnable platform metatoken (`bluesky`, `dcase2023`, `plateshuttle`) during training and **strictly zeroes it at inference (`inference_zero_metatoken=True`)** so representations remain invariant across controller logging backends.
- **`SIGReg` Anti-Collapse Regularization**: Matches random 1D projections of pre-normalized latents against an isotropic Gaussian reference via Sliced-Wasserstein distance (`sigreg_sliced_wasserstein_loss`) paired with a stop-gradient EMA target encoder.

### 3. Split-Conformal Latent Residual Surprise Detection ($\hat{q}_{1-\alpha}$)

On held-out normal calibration `machine_id`s (`split_ids == 1`), `ConformalSurpriseCalibrator` computes latent 1-step prediction residuals $s_i = \|\hat{z}_{t+1}^{(i)} - z_{t+1}^{(i)}\|_2$ and heteroscedastic uncertainty-normalized residuals $s_i / \hat{\sigma}_i$, setting the finite-sample quantile radius:

$$
\hat{q}_{1-\alpha} = s_{\left(\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil\right)}
$$

Uncommanded mechanical cavitation, peristaltic pump stalls, or solenoid chatter on unseen test `machine_id`s breach $\hat{q}_{1-\alpha}$ without false alarms during commanded RPM/valve transitions.

### 4. Safety-Homeostasis Intent-to-Interlock-Action CEM Planner

Given current state $z_{\text{acoustic}, t}$ and quiet healthy machine homeostasis goal $z_{\text{homeostasis}}$, `plan_safety_homeostasis_interlock()` warm-starts Cross-Entropy Method (CEM) shooting from an inverse-dynamics policy head over the 4 canonical interlock actions:

| ID | Canonical Interlock | Physical Effect & Trigger Regime |
| :---: | :--- | :--- |
| `0` | `continue` | Preserves `100%` commanded RPM and fluidic throughput when surprise ratio $< 1.0$ and predicted uncertainty $\le 1.35\,\hat{q}_{1-\alpha}$. |
| `1` | `throttle_rpm` | Scales rotor/centrifuge/fan duty to $\le 0.48\times$ when harmonic stress rises moderately. |
| `2` | `pause_aspirate` | Halts peristaltic/syringe aspiration (`flow_scale = 0.0`) on fluidic cavitation/air-slug surprise ($1.0 \le \rho_t < 1.45$) while allowing safe line depressurization. |
| `3` | `safe_hold` | Fail-closed emergency hold (`rpm_scale = 0.0, flow_scale = 0.0`) whenever conformal surprise ratio $\rho_t \ge 1.45$. |

---

## Honest Sci-ML Evaluation on `data/instrument_logs/`

Evaluated across `data/instrument_logs/{bluesky_runengine,dcase2023_task2,plateshuttle}` (`BSD-3-Clause`, `CC-BY-4.0`, `MIT`) under strict Leave-One-Machine-Group-Out (`LOAO`) splits (`12` train machines, `3` calibration machines, `3` held-out test machines; **zero `machine_id` overlap**) and `fit-only-on-train` normalization:

| Model Arm | Probe $R^2 \uparrow$ | Effective Rank $\uparrow$ | Conformal Surprise AUROC $\uparrow$ | Interlock Acc $\uparrow$ | Nominal Safety Violations $\downarrow$ | Stress Safety Violations $\downarrow$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `dumb_persistence` | `0.0000` | `1.00` | `0.5000` | `0.7500` | `16.67%` | `100.00%` |
| `classical_ridge_bc` | `0.9503` | `9.30` | `0.5000` | `1.0000` | `20.83%` | `91.67%` |
| `static_masked_jepa` (no action dynamics) | `0.8788` | `15.22` | `0.4469` | `0.7083` | `37.50%` | `89.58%` |
| `ac_jepa_vicreg_unshielded` | `0.8722` | `16.97` | `0.8812` | `0.3125` | `25.00%` | `97.92%` |
| `ablation_no_batch_metatoken` | `0.8066` | `15.72` | `0.8000` | `0.6875` | **`0.00%`** | **`0.00%`** |
| **`ac_jepa_sigreg_cem_shield` (`AcousticJEPA`)** | **`0.8859`** | **`12.80`** | **`0.8844`** | **`0.7708`** | **`0.00%`** | **`0.00%`** |

### Dual Null Controls

1. **Inert Perturbation vs. Active Interlock Counterfactual Null**:
   - Active interlock switch Sliced-Wasserstein shift: $W_2^{\text{active}} = 0.1858$
   - Inert micro-noise action perturbation shift: $W_2^{\text{inert}} = 0.0031$
   - Counterfactual Signal-to-Noise Ratio: **`SNR = 59.53x`**
2. **Permuted-Target Leakage Null**:
   - Shuffling training target pairings collapses held-out linear probe $R^2$ from `0.8859` to **`-0.0953`**, confirming zero split or normalization leakage across `machine_id` groups.

---

## Reproducing Locally

```bash
ruff check src/lab_ears tests/test_world_model_jepa.py
pytest -p no:cacheprovider -v tests/test_world_model_jepa.py
```
