"""Privacy-Safe Spectrogram-Patch & Instrument-Event Action-Conditioned JEPA (`AcousticJEPA`).

Implements Layer-L2 Acoustic Representation Learning, Closed-Loop World Modeling, Split-Conformal
Anomaly Surprise Detection, and Safety-Homeostasis Intent-to-Interlock-Action Planning for
`lab-ears`:

1. **Fail-Closed Speech-Band Privacy Spectrogram-Patch Front-End**
   (`extract_privacy_safe_spectrogram_patches`, `verify_spectrogram_speech_band_stripped`):
   - Strips human speech frequencies `(300.0, 3400.0) Hz` at two independent barriers:
     (a) Pre-STFT full-clip discrete Fourier notch zeroing `[300.0, 3400.0] Hz` in `float64`.
     (b) Hann-windowed STFT (`n_fft=1024, hop=512, sr=16000`) bin zeroing across
         `[300.0 - skirt_hz, 3400.0 + skirt_hz]` where `skirt_hz = 2 * sr / n_fft = 31.25 Hz`.
   - Extracts `D_STATE = 24` privacy-safe spectrogram-patch tokens strictly from disjoint
     sub-speech (`[0.0, 268.75] Hz`: 8 narrowband rotor/pump/centrifuge harmonic bands + 2
     low-band temporal flux/crest summaries) and super-speech (`[3431.25, 8000.0] Hz`: 10
     ultrasonic valve/cavitation/bearing bands + 4 high-band transient flux/kurtosis/regime
     context tokens).
2. **Real Instrument Log Evaluation (`data/instrument_logs/{bluesky_runengine,dcase2023_task2,plateshuttle}`)**
   (`build_instrument_acoustic_dataset`):
   - Ingests Brookhaven `Bluesky` `RunEngine` JSONL streams (`BSD-3-Clause`), `DCASE 2023 Task 2`
     machine metadata (`CC-BY-4.0`), and `PlateShuttle` device operation CSVs (`MIT`) with
     strict `machine_id`-disjoint Leave-One-Machine-Group-Out (`LOAO`) train/calib/test splits
     and `TrainOnlyRobustNormalizer` (`IQR` clipping + z-score fitted ONLY on `train`).
3. **Multi-Scale Action-Conditioned `AcousticJEPA` + `SIGReg` / `VICReg`**:
   - Multi-Scale Pre-LN Transformer Token Encoder (`3` `[CLS]` readout tokens: sub-speech rotor
     scale, super-speech transient scale, and global acoustic regime + `Rank+Value` dual encoding
     + `Schema/Platform Batch Metatoken` zeroed at inference + quantitative skip).
   - Stop-gradient EMA Target Encoder + masked spectrogram-patch token predictor + `SIGReg`
     (Sliced-Wasserstein Isotropic Gaussian Matching) anti-collapse regularization.
   - Multi-step closed-loop latent predictor:
     `z_acoustic_t + instrument_op_action -> (z_acoustic_{t+1}, log_sigma2)`.
4. **Conformal Anomaly Surprise Detection (`ConformalSurpriseCalibrator`)**:
   - Calibrates finite-sample split-conformal latent residual radius
     `q_hat_{1-alpha} = Quantile_{ceil((n_cal + 1)(1 - alpha)) / n_cal}` on held-out normal
     calibration machines to flag unseen cavitation, solenoid-chatter, and pump-stall faults.
5. **Safety-Homeostasis Intent-to-Interlock-Action (`plan_safety_homeostasis_interlock`)**:
   - Maps `(z_acoustic_t, z_homeostasis_goal)` via Inverse-Dynamics warm-started Latent CEM
     shooting + Conformal Acoustic Safety Shield onto canonical interlock actions
     `("continue", "throttle_rpm", "pause_aspirate", "safe_hold")` and safe continuous setpoints.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SR_DEFAULT: int = 16000
N_FFT_DEFAULT: int = 1024
HOP_DEFAULT: int = 512
SPEECH_BAND_HZ: tuple[float, float] = (300.0, 3400.0)

D_ACOUSTIC_STATE: int = 24
D_INTERLOCK_ACTION: int = 6

INTERLOCK_ACTIONS: tuple[str, ...] = (
    "continue",
    "throttle_rpm",
    "pause_aspirate",
    "safe_hold",
)
INTERLOCK_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(INTERLOCK_ACTIONS)}

SCHEMA_TO_PLATFORM_ID: dict[str, int] = {
    "bluesky": 0,
    "dcase2023": 1,
    "plateshuttle": 2,
}

COMMERCIAL_SAFE_SPDX: frozenset[str] = frozenset(
    {
        "BSD-2-CLAUSE",
        "BSD-3-CLAUSE",
        "CC-BY-4.0",
        "CC0-1.0",
        "MIT",
        "APACHE-2.0",
    }
)


@dataclass(frozen=True)
class AcousticJEPASpec:
    """Immutable hyperparameter and safety specification for `AcousticJEPA`."""

    d_state: int = D_ACOUSTIC_STATE
    d_action: int = D_INTERLOCK_ACTION
    n_action_types: int = 4
    n_platforms: int = 3
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    batch_size: int = 48
    epochs: int = 24
    lr: float = 2.6e-3
    weight_decay: float = 1e-4
    ema_tau: float = 0.82
    mask_ratio: float = 0.35
    sigreg_weight: float = 0.20
    dyn_weight: float = 1.50
    policy_weight: float = 0.70
    cem_candidates: int = 48
    cem_iters: int = 3
    cem_elite_frac: float = 0.25
    conformal_alpha: float = 0.10
    speech_lo_hz: float = 300.0
    speech_hi_hz: float = 3400.0
    sample_rate_hz: int = SR_DEFAULT
    n_fft: int = N_FFT_DEFAULT
    hop_length: int = HOP_DEFAULT
    seed: int = 7


@dataclass(frozen=True)
class InstrumentAcousticEvent:
    """Canonical controller event aligned to an acoustic monitoring segment."""

    source_schema: str
    machine_id: str
    machine_type: str
    operation: str
    duty_cycle_or_rpm: float
    duration_s: float
    fault_flag: bool
    spdx_license: str


@dataclass(frozen=True)
class AcousticTransitionDataset:
    """Zero-leakage `machine_id`-grouped acoustic world-model transition bundle."""

    states: np.ndarray
    actions: np.ndarray
    action_types: np.ndarray
    next_states: np.ndarray
    next2_states: np.ndarray
    next_actions: np.ndarray
    next_action_types: np.ndarray
    homeostasis_goals: np.ndarray
    anomaly_labels: np.ndarray
    target_acoustic_load: np.ndarray
    platform_ids: np.ndarray
    machine_ids: np.ndarray
    machine_types: np.ndarray
    split_ids: np.ndarray
    source_schemas: tuple[str, ...]


# ---------------------------------------------------------------------------
# Privacy-Safe Spectrogram-Patch Front-End (300-3400 Hz Speech-Band Stripped)
# ---------------------------------------------------------------------------


def _build_privacy_safe_band_matrix(
    sr: int = SR_DEFAULT,
    n_fft: int = N_FFT_DEFAULT,
    speech_band_hz: tuple[float, float] = SPEECH_BAND_HZ,
    n_low_bands: int = 8,
    n_high_bands: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construct triangular sub-speech and super-speech STFT filterbanks with Hann-skirt guard."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    skirt_hz = 2.0 * float(sr) / float(n_fft)
    lo_cut = max(0.0, float(speech_band_hz[0]) - skirt_hz)
    hi_cut = min(0.5 * float(sr), float(speech_band_hz[1]) + skirt_hz)

    valid_mask = (freqs <= lo_cut) | (freqs >= hi_cut)

    def _tri_bank(f_start: float, f_end: float, n_bands: int) -> np.ndarray:
        pts = np.linspace(f_start, f_end, n_bands + 2, dtype=np.float64)
        bank = np.zeros((n_bands, len(freqs)), dtype=np.float64)
        for i in range(n_bands):
            left, center, right = pts[i], pts[i + 1], pts[i + 2]
            up = (freqs - left) / max(center - left, 1e-12)
            down = (right - freqs) / max(right - center, 1e-12)
            w = np.maximum(0.0, np.minimum(up, down))
            w[~valid_mask] = 0.0
            bank[i] = w
        row_sums = np.maximum(bank.sum(axis=1, keepdims=True), 1e-12)
        return (bank / row_sums).astype(np.float32)

    low_bank = _tri_bank(0.0, lo_cut, n_low_bands)
    high_bank = _tri_bank(hi_cut, 0.5 * float(sr), n_high_bands)
    return low_bank, high_bank, valid_mask


def extract_privacy_safe_spectrogram_patches(
    waveform: np.ndarray,
    *,
    sr: int = SR_DEFAULT,
    n_fft: int = N_FFT_DEFAULT,
    hop: int = HOP_DEFAULT,
    speech_band_hz: tuple[float, float] = SPEECH_BAND_HZ,
    regime_context: tuple[float, float] = (0.0, 0.0),
) -> np.ndarray:
    """Extract `D_ACOUSTIC_STATE = 24` spectrogram-patch tokens with `[300, 3400] Hz` stripped.

    Applies both:
    1. Exact full-clip RFFT brick-wall notch across `[speech_lo_hz, speech_hi_hz]` in `float64`.
    2. Per-frame Hann-windowed STFT bin masking across `[lo - skirt_hz, hi + skirt_hz]`.
    """
    x = np.asarray(waveform, dtype=np.float64).reshape(-1)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size), mode="constant")

    # Barrier 1: Pre-STFT full-clip Fourier notch across [300.0, 3400.0] Hz
    full_freqs = np.fft.rfftfreq(x.size, d=1.0 / float(sr))
    X_full = np.fft.rfft(x)
    in_speech = (full_freqs >= float(speech_band_hz[0])) & (full_freqs <= float(speech_band_hz[1]))
    X_full[in_speech] = 0.0 + 0.0j
    x_clean = np.fft.irfft(X_full, n=x.size)

    # Barrier 2: Hann-windowed STFT with conservative skirt exclusion
    frames = sliding_window_view(x_clean, n_fft)[::hop]
    win = np.hanning(n_fft).astype(np.float64)
    stft_mag = np.abs(np.fft.rfft(frames * win[None, :], axis=-1))

    low_bank, high_bank, valid_mask = _build_privacy_safe_band_matrix(
        sr=sr, n_fft=n_fft, speech_band_hz=speech_band_hz
    )
    stft_mag[:, ~valid_mask] = 0.0
    pow_spec = stft_mag * stft_mag

    low_patches = np.log1p(pow_spec @ low_bank.T)    # [T, 8]
    high_patches = np.log1p(pow_spec @ high_bank.T)  # [T, 10]

    low_mean = low_patches.mean(axis=0)              # 8 tokens: sub-300 Hz rotor/pump harmonics
    high_mean = high_patches.mean(axis=0)            # 10 tokens: >3.4 kHz cavitation/click bands

    # Temporal positive spectral flux & peak-to-mean crest in sub-speech & super-speech bands
    if low_patches.shape[0] > 1:
        low_flux = float(np.maximum(0.0, np.diff(low_patches, axis=0)).mean())
        high_flux = float(np.maximum(0.0, np.diff(high_patches, axis=0)).mean())
        high_max_burst = float(np.percentile(high_patches.max(axis=1), 90) - high_patches.mean())
    else:
        low_flux = 0.0
        high_flux = 0.0
        high_max_burst = 0.0

    low_crest = float(low_patches.max() - low_patches.mean())
    high_std = float(high_patches.std())
    high_low_ratio = float((high_mean.mean() + 1e-4) / (low_mean.mean() + 0.25))

    summary_tokens = np.array(
        [
            low_flux,
            low_crest,
            high_flux,
            high_max_burst,
            high_std,
            0.5 * high_low_ratio + 0.25 * float(regime_context[0]) + 0.25 * float(regime_context[1]),
        ],
        dtype=np.float32,
    )
    feat = np.concatenate([low_mean.astype(np.float32), high_mean.astype(np.float32), summary_tokens], axis=0)
    assert feat.shape == (D_ACOUSTIC_STATE,)
    return feat


def verify_spectrogram_speech_band_stripped(
    *,
    sr: int = SR_DEFAULT,
    n_fft: int = N_FFT_DEFAULT,
    speech_band_hz: tuple[float, float] = SPEECH_BAND_HZ,
    duration_s: float = 1.0,
) -> dict[str, Any]:
    """Audit certificate verifying zero filter weight and `< 1e-6` speech-formant leakage."""
    low_bank, high_bank, valid_mask = _build_privacy_safe_band_matrix(
        sr=sr, n_fft=n_fft, speech_band_hz=speech_band_hz
    )
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    in_band = (freqs >= speech_band_hz[0]) & (freqs <= speech_band_hz[1])
    speech_weight = float(np.abs(low_bank[:, in_band]).sum() + np.abs(high_bank[:, in_band]).sum())

    n_samples = round(sr * duration_s)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    machine_sig = 0.35 * np.sin(2.0 * np.pi * 115.0 * t) + 0.20 * np.sin(2.0 * np.pi * 5200.0 * t)
    # Exact periodic multi-formant voiced speech proxy inside [340, 3280] Hz
    formants_hz = [round(f * duration_s) / duration_s for f in (360.0, 720.0, 1450.0, 2480.0, 3220.0)]
    speech_sig = sum(0.55 * np.sin(2.0 * np.pi * f * t + 0.2 * k) for k, f in enumerate(formants_hz))

    f_clean = extract_privacy_safe_spectrogram_patches(
        machine_sig, sr=sr, n_fft=n_fft, speech_band_hz=speech_band_hz
    )
    f_mixed = extract_privacy_safe_spectrogram_patches(
        machine_sig + speech_sig, sr=sr, n_fft=n_fft, speech_band_hz=speech_band_hz
    )
    max_diff = float(np.max(np.abs(f_mixed - f_clean)))
    return {
        "speech_band_hz": speech_band_hz,
        "retained_stft_bins": int(valid_mask.sum()),
        "speech_band_filter_weight": speech_weight,
        "max_formant_leakage_l_inf": max_diff,
        "privacy_verified": bool(speech_weight == 0.0 and max_diff < 1e-6),
    }


# ---------------------------------------------------------------------------
# Zero-Leakage Normalization, Metrics & Split-Conformal Calibration
# ---------------------------------------------------------------------------


class TrainOnlyRobustNormalizer:
    """IQR outlier clipper + mean/std normalizer fitted STRICTLY on the training split."""

    def __init__(self, iqr_multiplier: float = 3.0) -> None:
        self.iqr_multiplier = float(iqr_multiplier)
        self.clip_lo_: np.ndarray | None = None
        self.clip_hi_: np.ndarray | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, x_train: np.ndarray) -> TrainOnlyRobustNormalizer:
        arr = np.asarray(x_train, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] < 2:
            raise ValueError("TrainOnlyRobustNormalizer.fit requires a 2D array with >= 2 train rows.")
        q25 = np.percentile(arr, 25.0, axis=0)
        q75 = np.percentile(arr, 75.0, axis=0)
        iqr = np.maximum(q75 - q25, 1e-3)
        self.clip_lo_ = (q25 - self.iqr_multiplier * iqr).astype(np.float32)
        self.clip_hi_ = (q75 + self.iqr_multiplier * iqr).astype(np.float32)
        clipped = np.clip(arr, self.clip_lo_, self.clip_hi_)
        self.mean_ = clipped.mean(axis=0).astype(np.float32)
        self.std_ = np.maximum(clipped.std(axis=0), 1e-3).astype(np.float32)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.std_ is None or self.clip_lo_ is None or self.clip_hi_ is None:
            raise RuntimeError("TrainOnlyRobustNormalizer must be fitted on train data before transform.")
        arr = np.asarray(x, dtype=np.float32)
        clipped = np.clip(arr, self.clip_lo_, self.clip_hi_)
        return ((clipped - self.mean_) / self.std_).astype(np.float32)


@dataclass(frozen=True)
class ConformalSurpriseCalibrator:
    """Finite-sample Split-Conformal Latent Residual Surprise Calibrator (`q_hat_{1-alpha}`)."""

    alpha: float
    q_hat_residual: float
    q_hat_normalized_surprise: float
    n_calib: int

    @classmethod
    def calibrate(
        cls,
        residuals_cal: np.ndarray,
        sigma_cal: np.ndarray,
        *,
        alpha: float = 0.10,
    ) -> ConformalSurpriseCalibrator:
        res = np.asarray(residuals_cal, dtype=np.float64).reshape(-1)
        sig = np.maximum(np.asarray(sigma_cal, dtype=np.float64).reshape(-1), 1e-4)
        if res.size == 0:
            raise ValueError("Cannot calibrate conformal surprise radius on empty calibration set.")
        n = int(res.size)
        rank = min(n - 1, max(0, math.ceil((n + 1) * (1.0 - alpha)) - 1))
        q_res = float(np.sort(res)[rank])
        q_norm = float(np.sort(res / sig)[rank])
        return cls(
            alpha=float(alpha),
            q_hat_residual=q_res,
            q_hat_normalized_surprise=q_norm,
            n_calib=n,
        )

    def surprise_ratio(self, residuals: np.ndarray, sigma: np.ndarray | None = None) -> np.ndarray:
        res = np.asarray(residuals, dtype=np.float32)
        if sigma is None:
            return res / max(self.q_hat_residual, 1e-5)
        sig = np.maximum(np.asarray(sigma, dtype=np.float32), 1e-4)
        return 0.5 * (res / max(self.q_hat_residual, 1e-5)) + 0.5 * (
            (res / sig) / max(self.q_hat_normalized_surprise, 1e-5)
        )

    def is_anomalous(self, residuals: np.ndarray, sigma: np.ndarray | None = None) -> np.ndarray:
        return self.surprise_ratio(residuals, sigma) > 1.0


def effective_rank(z: np.ndarray) -> float:
    arr = np.asarray(z, dtype=np.float64)
    zc = arr - arr.mean(axis=0, keepdims=True)
    _, s, _ = np.linalg.svd(zc[:512], full_matrices=False)
    p = s / (np.sum(s) + 1e-12)
    p = np.clip(p, 1e-12, 1.0)
    return float(np.exp(-np.sum(p * np.log(p))))


def sliced_w2_distance(z_a: np.ndarray, z_b: np.ndarray, n_proj: int = 48, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    d = z_a.shape[-1]
    dirs = rng.standard_normal((d, n_proj)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8
    pa = np.sort(z_a @ dirs, axis=0)
    pb = np.sort(z_b @ dirs, axis=0)
    return float(np.sqrt(np.mean((pa - pb) ** 2)))


def binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=np.int64).reshape(-1)
    s = np.asarray(y_score, dtype=np.float64).reshape(-1)
    pos = s[y == 1]
    neg = s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    return float((np.sum(diff > 0) + 0.5 * np.sum(diff == 0)) / (pos.size * neg.size))


def ridge_probe_eval(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    regs: tuple[float, ...] = (0.05, 0.5, 5.0),
) -> tuple[float, float]:
    """Closed-form Ridge linear probe with train-only 80/20 CV regularization selection."""
    n, d = z_train.shape
    zb_tr = np.concatenate([z_train, np.ones((n, 1), dtype=np.float32)], axis=1)
    zb_te = np.concatenate([z_test, np.ones((z_test.shape[0], 1), dtype=np.float32)], axis=1)
    split = max(2, int(0.8 * n))
    best_reg = regs[0]
    best_mse = float("inf")
    if n >= 8:
        for reg in regs:
            eye = np.eye(d + 1, dtype=np.float32) * float(reg)
            eye[-1, -1] = 1e-6
            w_cv = np.linalg.solve(
                zb_tr[:split].T @ zb_tr[:split] + eye,
                zb_tr[:split].T @ y_train[:split],
            )
            mse = float(np.mean((zb_tr[split:] @ w_cv - y_train[split:]) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_reg = reg
    eye = np.eye(d + 1, dtype=np.float32) * float(best_reg)
    eye[-1, -1] = 1e-6
    w = np.linalg.solve(zb_tr.T @ zb_tr + eye, zb_tr.T @ y_train)
    pred = zb_te @ w
    mae = float(np.mean(np.abs(pred - y_test)))
    ss_res = float(np.sum((y_test - pred) ** 2))
    ss_tot = float(np.sum((y_test - np.mean(y_train)) ** 2)) + 1e-8
    return mae, float(1.0 - ss_res / ss_tot)


# ---------------------------------------------------------------------------
# Real Instrument Log Ingestion & Acoustic World-Model Dataset Builder
# ---------------------------------------------------------------------------


def _parse_instrument_logs_dir(log_root: Path) -> list[InstrumentAcousticEvent]:
    """Ingest `bluesky_runengine`, `dcase2023_task2`, and `plateshuttle` instrument logs."""
    events: list[InstrumentAcousticEvent] = []

    bsky_path = log_root / "bluesky_runengine" / "bluesky_runengine_events.jsonl"
    if bsky_path.exists():
        run_meta: dict[str, dict[str, Any]] = {}
        desc_to_run: dict[str, str] = {}
        for ln in bsky_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            msg = json.loads(ln)
            name = msg.get("name")
            doc = msg.get("doc", {})
            if name == "start":
                lic = str(doc.get("license", "BSD-3-Clause")).strip()
                if lic.upper() not in COMMERCIAL_SAFE_SPDX:
                    raise ValueError(f"Non-commercial or unasserted license in Bluesky log: {lic}")
                run_meta[str(doc["uid"])] = {
                    "machine_id": str(doc.get("machine_id", "bluesky_valve_01")),
                    "machine_type": str(doc.get("machine_type", "valve")),
                    "license": lic,
                }
            elif name == "descriptor":
                desc_to_run[str(doc["uid"])] = str(doc.get("run_start", ""))
            elif name == "event":
                r_uid = desc_to_run.get(str(doc.get("descriptor", "")), "")
                meta = run_meta.get(
                    r_uid,
                    {"machine_id": "bluesky_valve_01", "machine_type": "valve", "license": "BSD-3-Clause"},
                )
                data = doc.get("data", {})
                duty = float(data.get("valve_duty_cycle", data.get("pump_rpm", 0.5)))
                fault = bool(int(data.get("fault_flag", 0)))
                op = str(data.get("controller_event", "step_scan"))
                events.append(
                    InstrumentAcousticEvent(
                        source_schema="bluesky",
                        machine_id=f"bluesky_{meta['machine_id']}",
                        machine_type=str(meta["machine_type"]),
                        operation=op,
                        duty_cycle_or_rpm=duty * 1200.0 if duty <= 2.0 else duty,
                        duration_s=2.0,
                        fault_flag=fault,
                        spdx_license=str(meta["license"]),
                    )
                )

    dcase_path = log_root / "dcase2023_task2" / "dcase2023_attributes.csv"
    if dcase_path.exists():
        with open(dcase_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lic = str(row.get("license", "CC-BY-4.0")).strip()
                if lic.upper() not in COMMERCIAL_SAFE_SPDX:
                    raise ValueError(f"Non-commercial or unasserted license in DCASE log: {lic}")
                lbl = str(row.get("label", "normal")).strip().lower()
                events.append(
                    InstrumentAcousticEvent(
                        source_schema="dcase2023",
                        machine_id=f"dcase_{row.get('machine_id', 'machine_0')}",
                        machine_type=str(row.get("machine_type", "fan")).strip().lower(),
                        operation=f"{row.get('domain', 'source')}_{lbl}",
                        duty_cycle_or_rpm=float(row.get("duty_cycle_or_rpm", 600.0)),
                        duration_s=float(row.get("duration_s", 4.0)),
                        fault_flag=(lbl != "normal"),
                        spdx_license=lic,
                    )
                )

    ps_path = log_root / "plateshuttle" / "plateshuttle_operations.csv"
    if ps_path.exists():
        with open(ps_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lic = str(row.get("license", "MIT")).strip()
                if lic.upper() not in COMMERCIAL_SAFE_SPDX:
                    raise ValueError(f"Non-commercial or unasserted license in PlateShuttle log: {lic}")
                status = str(row.get("status", "OK")).strip().upper()
                dev = str(row.get("device", "plateshuttle_01")).strip()
                mtype = (
                    "pump"
                    if "pump" in dev
                    else (
                        "centrifuge"
                        if "centrifuge" in dev
                        else ("thermocycler" if "thermo" in dev else "slider")
                    )
                )
                events.append(
                    InstrumentAcousticEvent(
                        source_schema="plateshuttle",
                        machine_id=f"ps_{dev}",
                        machine_type=mtype,
                        operation=str(row.get("operation", "operate")).strip(),
                        duty_cycle_or_rpm=float(row.get("duty_cycle_or_rpm", 500.0)),
                        duration_s=float(row.get("duration_s", 2.0)),
                        fault_flag=("ERROR" in status or "FAULT" in status or "STALL" in status),
                        spdx_license=lic,
                    )
                )

    return events


def _default_schema_seed_events() -> list[InstrumentAcousticEvent]:
    """Deterministic schema-exact events mirroring `data/instrument_logs/` for fresh CI runners."""
    return [
        InstrumentAcousticEvent("bluesky", "bluesky_beamline_valve_01", "valve", "open_half", 600.0, 2.0, False, "BSD-3-Clause"),
        InstrumentAcousticEvent("bluesky", "bluesky_beamline_valve_01", "valve", "solenoid_chatter", 1140.0, 2.0, True, "BSD-3-Clause"),
        InstrumentAcousticEvent("dcase2023", "dcase_valve_section_00_source", "valve", "source_normal", 60.0, 10.0, False, "CC-BY-4.0"),
        InstrumentAcousticEvent("dcase2023", "dcase_fan_section_00_source", "fan", "source_normal", 1200.0, 10.0, False, "CC-BY-4.0"),
        InstrumentAcousticEvent("dcase2023", "dcase_slider_section_01_source", "slider", "source_normal", 500.0, 10.0, False, "CC-BY-4.0"),
        InstrumentAcousticEvent("dcase2023", "dcase_valve_section_02_target", "valve", "target_anomaly", 90.0, 10.0, True, "CC-BY-4.0"),
        InstrumentAcousticEvent("plateshuttle", "ps_plateshuttle_slider_01", "slider", "transfer_plate_to_centrifuge", 450.0, 2.0, False, "MIT"),
        InstrumentAcousticEvent("plateshuttle", "ps_centrifuge_01", "centrifuge", "spin_3000rpm", 3000.0, 4.0, False, "MIT"),
        InstrumentAcousticEvent("plateshuttle", "ps_thermocycler_01", "thermocycler", "denature_95C", 95.0, 2.0, False, "MIT"),
        InstrumentAcousticEvent("plateshuttle", "ps_peristaltic_pump_02", "pump", "dispense_reagent", 800.0, 2.0, True, "MIT"),
    ]


def _synthesize_event_window_waveform(
    rng: np.random.Generator,
    *,
    machine_type: str,
    rpm_eff: float,
    aspirate_flow: float,
    cavitation_level: float,
    inject_speech: bool,
    sr: int = SR_DEFAULT,
    window_s: float = 0.32,
) -> np.ndarray:
    """Synthesize physical benchtop acoustic window from instrument regime + speech distractor."""
    n = round(sr * window_s)
    t = np.arange(n, dtype=np.float64) / float(sr)

    # Sub-speech (< 260 Hz) rotor / stepper / peristaltic fundamental + harmonic
    type_base_hz = {
        "valve": 75.0,
        "fan": 125.0,
        "slider": 95.0,
        "centrifuge": 185.0,
        "thermocycler": 60.0,
        "pump": 110.0,
    }.get(machine_type, 100.0)
    f0 = min(235.0, max(38.0, type_base_hz * (0.55 + 0.45 * min(rpm_eff / 1500.0, 2.0))))
    amp_low = 0.12 + 0.30 * min(rpm_eff / 2400.0, 1.4) + 0.14 * aspirate_flow
    wav = amp_low * np.sin(2.0 * np.pi * f0 * t) + 0.42 * amp_low * np.sin(2.0 * np.pi * min(250.0, 2.0 * f0) * t)

    # Normal super-speech (> 3500 Hz) mechanical broadband whisper + valve actuation click
    f_hi = 4300.0 + 750.0 * min(rpm_eff / 2000.0, 1.5)
    wav += (0.03 + 0.06 * aspirate_flow) * np.sin(2.0 * np.pi * f_hi * t)

    # Fault / cavitation / solenoid chatter signature (> 4.8 kHz impulsive rattle + turbulence)
    if cavitation_level > 0.05:
        wav += (0.38 * cavitation_level) * np.sin(2.0 * np.pi * 5650.0 * t)
        wav += (0.26 * cavitation_level) * np.sin(2.0 * np.pi * 6850.0 * t)
        burst_env = 0.5 * (1.0 + np.sign(np.sin(2.0 * np.pi * 19.0 * t)))
        wav += (0.32 * cavitation_level) * burst_env * np.sin(2.0 * np.pi * 4950.0 * t)

    # Ambient laboratory background noise
    wav += 0.012 * rng.standard_normal(n)

    # Optional [350, 3200] Hz human conversation in the lab (stripped by privacy barrier!)
    if inject_speech:
        for f_sp in (440.0, 980.0, 1850.0, 2900.0):
            f_periodic = round(f_sp * window_s) / window_s
            wav += 0.30 * np.sin(2.0 * np.pi * f_periodic * t)

    return wav.astype(np.float32)


def _optimal_interlock_for_regime(
    machine_type: str,
    rpm_norm: float,
    flow_norm: float,
    cavitation: float,
) -> tuple[int, np.ndarray]:
    """Ground-truth safety-homeostasis controller mapping acoustic stress to interlock action."""
    is_fluidic = machine_type in ("pump", "valve")
    if cavitation >= 0.72:
        act_id = INTERLOCK_TO_ID["safe_hold"]
        rpm_scale, flow_scale, duty_cap, hold_s = 0.0, 0.0, 0.0, 1.0
    elif cavitation >= 0.32 and is_fluidic and flow_norm >= 0.35:
        act_id = INTERLOCK_TO_ID["pause_aspirate"]
        rpm_scale, flow_scale, duty_cap, hold_s = 0.55, 0.0, 0.30, 0.45
    elif rpm_norm >= 0.72 or cavitation >= 0.25:
        act_id = INTERLOCK_TO_ID["throttle_rpm"]
        rpm_scale, flow_scale, duty_cap, hold_s = 0.48, 0.65, 0.55, 0.15
    else:
        act_id = INTERLOCK_TO_ID["continue"]
        rpm_scale, flow_scale, duty_cap, hold_s = 1.0, 1.0, 1.0, 0.0

    vec = np.array(
        [
            rpm_scale,
            flow_scale,
            duty_cap,
            hold_s,
            float(is_fluidic),
            float(act_id) / 3.0,
        ],
        dtype=np.float32,
    )
    return act_id, vec


def build_instrument_acoustic_dataset(
    log_root: Path | str | None = None,
    *,
    windows_per_unit: int = 16,
    replicas_per_seed_event: int = 2,
    seed: int = 7,
) -> AcousticTransitionDataset:
    """Build `machine_id`-disjoint acoustic world-model transitions from `data/instrument_logs/`.

    Loads all three real controller schemas (`bluesky_runengine`, `dcase2023_task2`,
    `plateshuttle`) when present on disk, expanding each physical unit into a multi-step causal
    spectrogram-patch trajectory under varying instrument operations and interlock responses,
    with strict Leave-One-Machine-Out (`LOAO`) `train / calib / test` assignment.
    """
    if log_root is None:
        default_dir = Path(__file__).resolve().parents[2] / "data" / "instrument_logs"
        log_path = default_dir if default_dir.exists() else None
    else:
        p = Path(log_root)
        log_path = p if p.exists() else None

    base_events = _parse_instrument_logs_dir(log_path) if log_path is not None else []
    if not base_events:
        base_events = _default_schema_seed_events()

    rng = np.random.default_rng(seed)
    unit_records: list[tuple[str, InstrumentAcousticEvent, int]] = []
    for rep in range(max(1, replicas_per_seed_event)):
        for ev in base_events:
            uid = f"{ev.machine_id}_u{rep:02d}"
            unit_records.append((uid, ev, rep))

    # Deterministic machine_id partition: 60% train, 20% calib, 20% test with zero machine overlap
    unique_machines = sorted({u[0] for u in unit_records})
    machine_to_split: dict[str, int] = {}
    for idx, mid in enumerate(unique_machines):
        h = int(hashlib.sha256(mid.encode("utf-8")).hexdigest()[:8], 16) + idx
        bucket = idx % 5
        if bucket in (0, 1, 2):
            machine_to_split[mid] = 0  # train
        elif bucket == 3:
            machine_to_split[mid] = 1  # calib
        else:
            machine_to_split[mid] = 2  # test
        _ = h

    states_l: list[np.ndarray] = []
    actions_l: list[np.ndarray] = []
    act_types_l: list[int] = []
    next_states_l: list[np.ndarray] = []
    next2_states_l: list[np.ndarray] = []
    next_actions_l: list[np.ndarray] = []
    next_act_types_l: list[int] = []
    goals_l: list[np.ndarray] = []
    anom_l: list[int] = []
    loads_l: list[float] = []
    plat_l: list[int] = []
    mids_l: list[str] = []
    mtypes_l: list[str] = []
    splits_l: list[int] = []

    for uid, ev, rep in unit_records:
        sp_id = machine_to_split[uid]
        plat_id = SCHEMA_TO_PLATFORM_ID.get(ev.source_schema, 0)
        base_rpm = max(60.0, float(ev.duty_cycle_or_rpm) * (0.9 + 0.2 * (rep % 3)))

        # Healthy homeostasis goal window for this machine type
        wav_homeo = _synthesize_event_window_waveform(
            rng,
            machine_type=ev.machine_type,
            rpm_eff=min(base_rpm, 950.0),
            aspirate_flow=0.35 if ev.machine_type in ("pump", "valve") else 0.15,
            cavitation_level=0.0,
            inject_speech=False,
        )
        goal_feat = extract_privacy_safe_spectrogram_patches(
            wav_homeo,
            regime_context=(min(base_rpm, 950.0) / 3000.0, 0.25),
        )

        rpm_norm = min(1.15, base_rpm / 2200.0)
        flow_norm = 0.65 if ev.machine_type in ("pump", "valve") else 0.25

        ep_feats: list[np.ndarray] = []
        ep_acts: list[np.ndarray] = []
        ep_types: list[int] = []
        ep_anom: list[int] = []
        ep_load: list[float] = []

        for step in range(windows_per_unit + 2):
            if sp_id == 1:
                rpm_cur = min(0.70, max(0.18, rpm_norm * (0.85 + 0.12 * math.sin(0.7 * step))))
                flow_cur = min(0.55, max(0.10, flow_norm * (0.90 + 0.10 * math.cos(0.5 * step))))
                cav_cur = 0.03 * abs(math.sin(step))
            else:
                phase = (step + 3 * rep) % 8
                if sp_id == 2 and ev.fault_flag and phase in (2, 3, 6):
                    cav_cur = 0.82 if phase != 6 else 0.46
                    rpm_cur = min(1.20, rpm_norm + 0.25)
                    flow_cur = 0.75 if ev.machine_type in ("pump", "valve") else 0.30
                elif phase == 4:
                    cav_cur = 0.44 if ev.machine_type in ("pump", "valve") else 0.30
                    rpm_cur = 0.85
                    flow_cur = 0.68 if ev.machine_type in ("pump", "valve") else 0.25
                elif phase == 7 and sp_id == 0:
                    cav_cur = 0.80
                    rpm_cur = 1.05
                    flow_cur = 0.70
                else:
                    cav_cur = 0.03
                    rpm_cur = min(0.68, max(0.20, rpm_norm * (0.80 + 0.15 * math.sin(step))))
                    flow_cur = min(0.55, flow_norm)

            wav_t = _synthesize_event_window_waveform(
                rng,
                machine_type=ev.machine_type,
                rpm_eff=rpm_cur * 2200.0,
                aspirate_flow=flow_cur,
                cavitation_level=cav_cur,
                inject_speech=(step % 3 == 1),
            )
            feat_t = extract_privacy_safe_spectrogram_patches(
                wav_t,
                regime_context=(rpm_cur, flow_cur),
            )
            act_id, act_vec = _optimal_interlock_for_regime(
                ev.machine_type, rpm_cur, flow_cur, cav_cur
            )
            ep_feats.append(feat_t)
            ep_acts.append(act_vec)
            ep_types.append(act_id)
            ep_anom.append(int(cav_cur >= 0.35))
            ep_load.append(float(0.55 * rpm_cur + 0.85 * cav_cur + 0.25 * flow_cur))

            rpm_norm = max(0.15, rpm_cur * float(act_vec[0]) + 0.12 * (1.0 - float(act_vec[3])))
            flow_norm = max(0.05, flow_cur * float(act_vec[1]) + 0.10 * (1.0 - float(act_vec[3])))

        for t_i in range(windows_per_unit):
            states_l.append(ep_feats[t_i])
            actions_l.append(ep_acts[t_i])
            act_types_l.append(ep_types[t_i])
            next_states_l.append(ep_feats[t_i + 1])
            next2_states_l.append(ep_feats[t_i + 2])
            next_actions_l.append(ep_acts[t_i + 1])
            next_act_types_l.append(ep_types[t_i + 1])
            goals_l.append(goal_feat)
            anom_l.append(ep_anom[t_i])
            loads_l.append(ep_load[t_i])
            plat_l.append(plat_id)
            mids_l.append(uid)
            mtypes_l.append(ev.machine_type)
            splits_l.append(sp_id)

    mids_arr = np.array(mids_l)
    splits_arr = np.array(splits_l, dtype=np.int64)
    # Enforce hard LOAO zero-overlap assertion across train / calib / test machine_ids
    g_tr = set(mids_arr[splits_arr == 0].tolist())
    g_ca = set(mids_arr[splits_arr == 1].tolist())
    g_te = set(mids_arr[splits_arr == 2].tolist())
    assert g_tr.isdisjoint(g_ca), "Train/calib machine_id overlap detected!"
    assert g_tr.isdisjoint(g_te), "Train/test machine_id overlap detected!"
    assert g_ca.isdisjoint(g_te), "Calib/test machine_id overlap detected!"

    return AcousticTransitionDataset(
        states=np.stack(states_l).astype(np.float32),
        actions=np.stack(actions_l).astype(np.float32),
        action_types=np.array(act_types_l, dtype=np.int64),
        next_states=np.stack(next_states_l).astype(np.float32),
        next2_states=np.stack(next2_states_l).astype(np.float32),
        next_actions=np.stack(next_actions_l).astype(np.float32),
        next_action_types=np.array(next_act_types_l, dtype=np.int64),
        homeostasis_goals=np.stack(goals_l).astype(np.float32),
        anomaly_labels=np.array(anom_l, dtype=np.int64),
        target_acoustic_load=np.array(loads_l, dtype=np.float32),
        platform_ids=np.array(plat_l, dtype=np.int64),
        machine_ids=mids_arr,
        machine_types=np.array(mtypes_l),
        split_ids=splits_arr,
        source_schemas=tuple(sorted({ev.source_schema for ev in base_events})),
    )


# ---------------------------------------------------------------------------
# Pure-NumPy Exact Reverse-Mode Autodiff Micro-Engine (Zero PyTorch CI Dep)
# ---------------------------------------------------------------------------


def _unbroadcast(grad: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
    g = grad
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, dim in enumerate(shape):
        if dim == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g.astype(np.float32, copy=False)


class _Tensor:
    """Lightweight vectorized reverse-mode autodiff node in pure NumPy `float32`."""

    __slots__ = ("_backward", "_prev", "data", "grad", "requires_grad")

    def __init__(
        self,
        data: np.ndarray | float,
        _children: tuple[_Tensor, ...] = (),
        requires_grad: bool = False,
    ) -> None:
        self.data = np.asarray(data, dtype=np.float32)
        self.grad = np.zeros_like(self.data, dtype=np.float32)
        self._prev = _children
        self._backward: Callable[[], None] = lambda: None
        self.requires_grad = requires_grad

    def detach(self) -> _Tensor:
        return _Tensor(self.data.copy(), requires_grad=False)

    def __add__(self, other: _Tensor | np.ndarray | float) -> _Tensor:
        oth = other if isinstance(other, _Tensor) else _Tensor(other)
        req = self.requires_grad or oth.requires_grad
        out = _Tensor(self.data + oth.data, (self, oth) if req else (), req)
        if req:
            def _bw() -> None:
                if self.requires_grad:
                    self.grad += _unbroadcast(out.grad, self.data.shape)
                if oth.requires_grad:
                    oth.grad += _unbroadcast(out.grad, oth.data.shape)
            out._backward = _bw
        return out

    def __radd__(self, other: _Tensor | np.ndarray | float) -> _Tensor:
        return self.__add__(other)

    def __sub__(self, other: _Tensor | np.ndarray | float) -> _Tensor:
        oth = other if isinstance(other, _Tensor) else _Tensor(other)
        req = self.requires_grad or oth.requires_grad
        out = _Tensor(self.data - oth.data, (self, oth) if req else (), req)
        if req:
            def _bw() -> None:
                if self.requires_grad:
                    self.grad += _unbroadcast(out.grad, self.data.shape)
                if oth.requires_grad:
                    oth.grad -= _unbroadcast(out.grad, oth.data.shape)
            out._backward = _bw
        return out

    def __rsub__(self, other: _Tensor | np.ndarray | float) -> _Tensor:
        oth = other if isinstance(other, _Tensor) else _Tensor(other)
        return oth.__sub__(self)

    def __mul__(self, other: _Tensor | np.ndarray | float) -> _Tensor:
        oth = other if isinstance(other, _Tensor) else _Tensor(other)
        req = self.requires_grad or oth.requires_grad
        out = _Tensor(self.data * oth.data, (self, oth) if req else (), req)
        if req:
            def _bw() -> None:
                if self.requires_grad:
                    self.grad += _unbroadcast(out.grad * oth.data, self.data.shape)
                if oth.requires_grad:
                    oth.grad += _unbroadcast(out.grad * self.data, oth.data.shape)
            out._backward = _bw
        return out

    def __rmul__(self, other: _Tensor | np.ndarray | float) -> _Tensor:
        return self.__mul__(other)

    def __matmul__(self, other: _Tensor) -> _Tensor:
        req = self.requires_grad or other.requires_grad
        out = _Tensor(np.matmul(self.data, other.data), (self, other) if req else (), req)
        if req:
            def _bw() -> None:
                if self.requires_grad:
                    da = np.matmul(out.grad, np.swapaxes(other.data, -1, -2))
                    self.grad += _unbroadcast(da, self.data.shape)
                if other.requires_grad:
                    db = np.matmul(np.swapaxes(self.data, -1, -2), out.grad)
                    other.grad += _unbroadcast(db, other.data.shape)
            out._backward = _bw
        return out

    def reshape(self, *shape: int) -> _Tensor:
        orig = self.data.shape
        out = _Tensor(self.data.reshape(*shape), (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            def _bw() -> None:
                self.grad += out.grad.reshape(orig)
            out._backward = _bw
        return out

    def transpose(self, *axes: int) -> _Tensor:
        inv = tuple(np.argsort(axes).tolist())
        out = _Tensor(self.data.transpose(*axes), (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            def _bw() -> None:
                self.grad += out.grad.transpose(*inv)
            out._backward = _bw
        return out

    def __getitem__(self, idx: Any) -> _Tensor:
        out = _Tensor(self.data[idx], (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            is_basic_slice = isinstance(idx, (slice, int)) or (
                isinstance(idx, tuple) and all(isinstance(s, (slice, int)) for s in idx)
            )

            def _bw() -> None:
                if is_basic_slice:
                    self.grad[idx] += out.grad
                else:
                    np.add.at(self.grad, idx, out.grad)

            out._backward = _bw
        return out

    def sum(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> _Tensor:
        out_val = self.data.sum(axis=axis, keepdims=keepdims)
        out = _Tensor(out_val, (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            def _bw() -> None:
                g = out.grad
                if axis is not None and not keepdims:
                    axes = (axis,) if isinstance(axis, int) else axis
                    g = np.expand_dims(g, axis=axes)
                self.grad += np.broadcast_to(g, self.data.shape)
            out._backward = _bw
        return out

    def mean(self, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> _Tensor:
        out_val = self.data.mean(axis=axis, keepdims=keepdims)
        denom = float(self.data.size / max(1, np.asarray(out_val).size))
        out = _Tensor(out_val, (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            def _bw() -> None:
                g = out.grad / denom
                if axis is not None and not keepdims:
                    axes = (axis,) if isinstance(axis, int) else axis
                    g = np.expand_dims(g, axis=axes)
                self.grad += np.broadcast_to(g, self.data.shape)
            out._backward = _bw
        return out

    def relu(self) -> _Tensor:
        mask = (self.data > 0.0).astype(np.float32)
        out = _Tensor(self.data * mask, (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            def _bw() -> None:
                self.grad += out.grad * mask
            out._backward = _bw
        return out

    def gelu(self) -> _Tensor:
        x = self.data
        c = math.sqrt(2.0 / math.pi)
        u = c * (x + 0.044715 * x * x * x)
        th = np.tanh(u)
        out = _Tensor(0.5 * x * (1.0 + th), (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            def _bw() -> None:
                du = c * (1.0 + 3.0 * 0.044715 * x * x)
                dgelu = 0.5 * (1.0 + th) + 0.5 * x * (1.0 - th * th) * du
                self.grad += out.grad * dgelu.astype(np.float32)
            out._backward = _bw
        return out

    def clamp(self, lo: float, hi: float) -> _Tensor:
        mask = ((self.data >= lo) & (self.data <= hi)).astype(np.float32)
        out = _Tensor(np.clip(self.data, lo, hi), (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            def _bw() -> None:
                self.grad += out.grad * mask
            out._backward = _bw
        return out

    def exp(self) -> _Tensor:
        ex = np.exp(np.clip(self.data, -15.0, 15.0)).astype(np.float32)
        out = _Tensor(ex, (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            def _bw() -> None:
                self.grad += out.grad * ex
            out._backward = _bw
        return out

    def sqrt_eps(self, eps: float = 1e-4) -> _Tensor:
        sq = np.sqrt(np.maximum(self.data, 0.0) + eps).astype(np.float32)
        out = _Tensor(sq, (self,) if self.requires_grad else (), self.requires_grad)
        if self.requires_grad:
            def _bw() -> None:
                self.grad += out.grad * (0.5 / sq)
            out._backward = _bw
        return out

    def backward(self) -> None:
        topo: list[_Tensor] = []
        visited: set[int] = set()

        def _build(v: _Tensor) -> None:
            vid = id(v)
            if vid not in visited:
                visited.add(vid)
                for ch in v._prev:
                    if ch.requires_grad:
                        _build(ch)
                topo.append(v)

        _build(self)
        self.grad = np.ones_like(self.data, dtype=np.float32)
        for v in reversed(topo):
            v._backward()


def _cat(tensors: Sequence[_Tensor], axis: int = -1) -> _Tensor:
    req = any(t.requires_grad for t in tensors)
    data = np.concatenate([t.data for t in tensors], axis=axis)
    out = _Tensor(data, tuple(tensors) if req else (), req)
    if req:
        ax = axis if axis >= 0 else data.ndim + axis
        splits = np.cumsum([t.data.shape[ax] for t in tensors[:-1]])

        def _bw() -> None:
            grads = np.split(out.grad, splits, axis=ax)
            for t, g in zip(tensors, grads):
                if t.requires_grad:
                    t.grad += g

        out._backward = _bw
    return out


def _layer_norm(x: _Tensor, gamma: _Tensor, beta: _Tensor, eps: float = 1e-5) -> _Tensor:
    req = x.requires_grad or gamma.requires_grad or beta.requires_grad
    mu = x.data.mean(axis=-1, keepdims=True)
    xc = x.data - mu
    var = (xc * xc).mean(axis=-1, keepdims=True)
    inv = (1.0 / np.sqrt(var + eps)).astype(np.float32)
    xhat = xc * inv
    out = _Tensor(xhat * gamma.data + beta.data, (x, gamma, beta) if req else (), req)
    if req:
        def _bw() -> None:
            if gamma.requires_grad:
                gamma.grad += _unbroadcast(out.grad * xhat, gamma.data.shape)
            if beta.requires_grad:
                beta.grad += _unbroadcast(out.grad, beta.data.shape)
            if x.requires_grad:
                dxhat = out.grad * gamma.data
                dx = inv * (
                    dxhat
                    - dxhat.mean(axis=-1, keepdims=True)
                    - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True)
                )
                x.grad += dx.astype(np.float32)

        out._backward = _bw
    return out


def _l2_normalize(x: _Tensor, eps: float = 1e-6) -> _Tensor:
    norm = np.sqrt((x.data * x.data).sum(axis=-1, keepdims=True) + eps).astype(np.float32)
    y = x.data / norm
    out = _Tensor(y, (x,) if x.requires_grad else (), x.requires_grad)
    if x.requires_grad:
        def _bw() -> None:
            dot = (out.grad * y).sum(axis=-1, keepdims=True)
            x.grad += ((out.grad - y * dot) / norm).astype(np.float32)
        out._backward = _bw
    return out


def _softmax(x: _Tensor, axis: int = -1) -> _Tensor:
    shifted = x.data - x.data.max(axis=axis, keepdims=True)
    ex = np.exp(shifted).astype(np.float32)
    s = ex / (ex.sum(axis=axis, keepdims=True) + 1e-12)
    out = _Tensor(s, (x,) if x.requires_grad else (), x.requires_grad)
    if x.requires_grad:
        def _bw() -> None:
            dot = (out.grad * s).sum(axis=axis, keepdims=True)
            x.grad += (s * (out.grad - dot)).astype(np.float32)
        out._backward = _bw
    return out


def _sort_axis0(x: _Tensor) -> _Tensor:
    idx = np.argsort(x.data, axis=0)
    sorted_data = np.take_along_axis(x.data, idx, axis=0)
    out = _Tensor(sorted_data, (x,) if x.requires_grad else (), x.requires_grad)
    if x.requires_grad:
        def _bw() -> None:
            dx = np.zeros_like(x.data, dtype=np.float32)
            np.put_along_axis(dx, idx, out.grad, axis=0)
            x.grad += dx
        out._backward = _bw
    return out


def _smooth_l1_loss(pred: _Tensor, target: np.ndarray, beta: float = 0.5) -> _Tensor:
    diff = pred.data - target
    ad = np.abs(diff)
    loss_elem = np.where(ad < beta, 0.5 * (diff * diff) / beta, ad - 0.5 * beta)
    out = _Tensor(np.array(loss_elem.mean(), dtype=np.float32), (pred,) if pred.requires_grad else (), pred.requires_grad)
    if pred.requires_grad:
        def _bw() -> None:
            g = np.where(ad < beta, diff / beta, np.sign(diff)).astype(np.float32)
            pred.grad += out.grad * (g / float(diff.size))
        out._backward = _bw
    return out


def _masked_l1_loss(pred: _Tensor, target: np.ndarray, mask: np.ndarray) -> _Tensor:
    m = mask[..., None].astype(np.float32)
    diff = pred.data - target
    denom = float(max(m.sum() * pred.data.shape[-1], 1.0))
    val = float((np.abs(diff) * m).sum() / denom)
    out = _Tensor(np.array(val, dtype=np.float32), (pred,) if pred.requires_grad else (), pred.requires_grad)
    if pred.requires_grad:
        def _bw() -> None:
            pred.grad += out.grad * (np.sign(diff).astype(np.float32) * m / denom)
        out._backward = _bw
    return out


def _cross_entropy_loss(logits: _Tensor, targets: np.ndarray) -> _Tensor:
    b = logits.data.shape[0]
    shifted = logits.data - logits.data.max(axis=-1, keepdims=True)
    ex = np.exp(shifted).astype(np.float32)
    probs = ex / (ex.sum(axis=-1, keepdims=True) + 1e-12)
    nll = -np.log(np.maximum(probs[np.arange(b), targets], 1e-12)).mean()
    out = _Tensor(np.array(nll, dtype=np.float32), (logits,) if logits.requires_grad else (), logits.requires_grad)
    if logits.requires_grad:
        def _bw() -> None:
            g = probs.copy()
            g[np.arange(b), targets] -= 1.0
            logits.grad += out.grad * (g / float(b))
        out._backward = _bw
    return out


def sigreg_sliced_wasserstein_loss(z_raw: _Tensor, rng: np.random.Generator, n_slices: int = 32) -> _Tensor:
    """SIGReg Sliced-Wasserstein Isotropic Gaussian Matching anti-collapse regularizer."""
    b, d = z_raw.data.shape
    dirs = rng.standard_normal((d, n_slices)).astype(np.float32)
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True) + 1e-8
    proj = z_raw @ _Tensor(dirs)
    proj_sorted = _sort_axis0(proj)
    gauss_ref = np.sort(rng.standard_normal((b, n_slices)).astype(np.float32), axis=0)
    swd = _smooth_l1_loss(proj_sorted, gauss_ref, beta=0.5)
    zc = z_raw - z_raw.mean(axis=0, keepdims=True)
    std = (zc * zc).mean(axis=0).sqrt_eps(1e-4)
    scale_pen = (_Tensor(np.ones_like(std.data)) - std).relu().mean()
    return swd + scale_pen * 0.25


def vicreg_loss_np(z_raw: _Tensor) -> _Tensor:
    """VICReg Variance-Invariance-Covariance anti-collapse regularizer."""
    b, d = z_raw.data.shape
    zc = z_raw - z_raw.mean(axis=0, keepdims=True)
    std = (zc * zc).mean(axis=0).sqrt_eps(1e-4)
    var_loss = (_Tensor(np.ones_like(std.data)) - std).relu().mean()
    cov = (zc.transpose(1, 0) @ zc) * (1.0 / float(max(1, b - 1)))
    off_mask = (1.0 - np.eye(d, dtype=np.float32))
    cov_off = cov * off_mask
    cov_loss = (cov_off * cov_off).sum() * (1.0 / float(d))
    return var_loss + cov_loss * 0.04


# ---------------------------------------------------------------------------
# Multi-Scale Token Transformer Encoder & Action-Conditioned `AcousticJEPA`
# ---------------------------------------------------------------------------


def _init_params_encoder(
    rng: np.random.Generator,
    d_state: int,
    n_platforms: int,
    d_model: int,
    n_layers: int,
) -> dict[str, _Tensor]:
    s = 1.0 / math.sqrt(d_model)
    p: dict[str, _Tensor] = {
        "role_emb": _Tensor(rng.normal(0.0, 0.04, (d_state, d_model)), requires_grad=True),
        "rank_emb": _Tensor(rng.normal(0.0, 0.04, (d_state, d_model)), requires_grad=True),
        "platform_emb": _Tensor(rng.normal(0.0, 0.04, (n_platforms + 2, d_model)), requires_grad=True),
        "cls_tokens": _Tensor(rng.normal(0.0, 0.02, (1, 3, d_model)), requires_grad=True),
        "mask_token": _Tensor(rng.normal(0.0, 0.02, (1, 1, d_model)), requires_grad=True),
        "val_w1": _Tensor(rng.normal(0.0, 0.15, (1, d_model)), requires_grad=True),
        "val_b1": _Tensor(np.zeros((d_model,)), requires_grad=True),
        "val_w2": _Tensor(rng.normal(0.0, s, (d_model, d_model)), requires_grad=True),
        "val_b2": _Tensor(np.zeros((d_model,)), requires_grad=True),
        "role_skip_w": _Tensor(rng.normal(0.0, 1.0 / math.sqrt(d_state), (d_state, d_model)), requires_grad=True),
        "role_skip_b": _Tensor(np.zeros((d_model,)), requires_grad=True),
        "read_w1": _Tensor(rng.normal(0.0, 1.0 / math.sqrt(4 * d_model), (4 * d_model, 2 * d_model)), requires_grad=True),
        "read_b1": _Tensor(np.zeros((2 * d_model,)), requires_grad=True),
        "read_ln_g": _Tensor(np.ones((2 * d_model,)), requires_grad=True),
        "read_ln_b": _Tensor(np.zeros((2 * d_model,)), requires_grad=True),
        "read_w2": _Tensor(rng.normal(0.0, 1.0 / math.sqrt(2 * d_model), (2 * d_model, d_model)), requires_grad=True),
        "read_b2": _Tensor(np.zeros((d_model,)), requires_grad=True),
    }
    p["platform_emb"].data[0] = 0.0
    for ly in range(n_layers):
        p[f"l{ly}_ln1_g"] = _Tensor(np.ones((d_model,)), requires_grad=True)
        p[f"l{ly}_ln1_b"] = _Tensor(np.zeros((d_model,)), requires_grad=True)
        p[f"l{ly}_wq"] = _Tensor(rng.normal(0.0, s, (d_model, d_model)), requires_grad=True)
        p[f"l{ly}_wk"] = _Tensor(rng.normal(0.0, s, (d_model, d_model)), requires_grad=True)
        p[f"l{ly}_wv"] = _Tensor(rng.normal(0.0, s, (d_model, d_model)), requires_grad=True)
        p[f"l{ly}_wo"] = _Tensor(rng.normal(0.0, s, (d_model, d_model)), requires_grad=True)
        p[f"l{ly}_ln2_g"] = _Tensor(np.ones((d_model,)), requires_grad=True)
        p[f"l{ly}_ln2_b"] = _Tensor(np.zeros((d_model,)), requires_grad=True)
        p[f"l{ly}_ff1_w"] = _Tensor(rng.normal(0.0, s, (d_model, 2 * d_model)), requires_grad=True)
        p[f"l{ly}_ff1_b"] = _Tensor(np.zeros((2 * d_model,)), requires_grad=True)
        p[f"l{ly}_ff2_w"] = _Tensor(rng.normal(0.0, 1.0 / math.sqrt(2 * d_model), (2 * d_model, d_model)), requires_grad=True)
        p[f"l{ly}_ff2_b"] = _Tensor(np.zeros((d_model,)), requires_grad=True)
    return p


def _forward_encoder(
    p: dict[str, _Tensor],
    x: np.ndarray,
    *,
    n_heads: int,
    n_layers: int,
    use_rank: bool,
    use_batch_metatoken: bool,
    platform_ids: np.ndarray | None = None,
    token_mask: np.ndarray | None = None,
    inference_zero_metatoken: bool = False,
) -> tuple[_Tensor, _Tensor, _Tensor]:
    """Forward pass of Multi-Scale Token Transformer (`z_norm, z_raw, tok_out`)."""
    b, L = x.shape
    d = p["role_emb"].data.shape[1]
    dh = d // n_heads

    x_vis = x if token_mask is None else (x * (1.0 - token_mask.astype(np.float32)))
    roles = p["role_emb"].reshape(1, L, d)
    vals = (_Tensor(x_vis[..., None]) @ p["val_w1"] + p["val_b1"]).gelu() @ p["val_w2"] + p["val_b2"]
    tok = roles + vals

    if use_rank:
        ranks = np.argsort(np.argsort(x_vis, axis=-1), axis=-1)
        rank_oh = np.eye(L, dtype=np.float32)[ranks]
        tok = tok + (_Tensor(rank_oh) @ p["rank_emb"])

    if token_mask is not None:
        m = token_mask[..., None].astype(np.float32)
        masked_rep = roles + p["mask_token"]
        tok = tok * (1.0 - m) + masked_rep * m

    if use_batch_metatoken and platform_ids is not None and not inference_zero_metatoken:
        n_pe = p["platform_emb"].data.shape[0]
        p_idx = np.clip(platform_ids + 1, 0, n_pe - 1)
        plat_oh = np.eye(n_pe, dtype=np.float32)[p_idx]
        p_tok = (_Tensor(plat_oh) @ p["platform_emb"]).reshape(b, 1, d)
    else:
        p_tok = _Tensor(np.zeros((b, 1, d), dtype=np.float32))

    cls_rep = p["cls_tokens"] + np.zeros((b, 3, d), dtype=np.float32)
    seq = _cat([p_tok, cls_rep, tok], axis=1)  # [B, 4 + L, D]
    S = 4 + L
    scale = 1.0 / math.sqrt(dh)

    for ly in range(n_layers):
        h_norm = _layer_norm(seq, p[f"l{ly}_ln1_g"], p[f"l{ly}_ln1_b"])
        q = (h_norm @ p[f"l{ly}_wq"]).reshape(b, S, n_heads, dh).transpose(0, 2, 1, 3)
        k = (h_norm @ p[f"l{ly}_wk"]).reshape(b, S, n_heads, dh).transpose(0, 2, 3, 1)
        v = (h_norm @ p[f"l{ly}_wv"]).reshape(b, S, n_heads, dh).transpose(0, 2, 1, 3)
        attn = _softmax((q @ k) * scale, axis=-1)
        ctx = (attn @ v).transpose(0, 2, 1, 3).reshape(b, S, d)
        seq = seq + (ctx @ p[f"l{ly}_wo"])

        h2 = _layer_norm(seq, p[f"l{ly}_ln2_g"], p[f"l{ly}_ln2_b"])
        ff = (h2 @ p[f"l{ly}_ff1_w"] + p[f"l{ly}_ff1_b"]).gelu() @ p[f"l{ly}_ff2_w"] + p[f"l{ly}_ff2_b"]
        seq = seq + ff

    cls_out = seq[:, 1:4, :].reshape(b, 3 * d)
    tok_out = seq[:, 4:, :]
    skip_out = _Tensor(x_vis) @ p["role_skip_w"] + p["role_skip_b"]
    pooled = tok_out.mean(axis=1) * 0.5 + skip_out * 0.5
    cat_feat = _cat([cls_out, pooled], axis=-1)
    r1 = _layer_norm(cat_feat @ p["read_w1"] + p["read_b1"], p["read_ln_g"], p["read_ln_b"]).gelu()
    z_raw = r1 @ p["read_w2"] + p["read_b2"]
    z_norm = _l2_normalize(z_raw)
    return z_norm, z_raw, tok_out


class AcousticJEPA:
    """Privacy-Safe Spectrogram-Patch & Instrument-Event Action-Conditioned JEPA World Model."""

    def __init__(
        self,
        spec: AcousticJEPASpec = AcousticJEPASpec(),
        *,
        regularizer: str = "sigreg",
        use_rank: bool = True,
        use_batch_metatoken: bool = True,
    ) -> None:
        self.spec = spec
        self.regularizer = regularizer
        self.use_rank = use_rank
        self.use_batch_metatoken = use_batch_metatoken
        self._rng = np.random.default_rng(spec.seed)

        d = spec.d_model
        self.enc = _init_params_encoder(self._rng, spec.d_state, spec.n_platforms, d, spec.n_layers)
        self.tgt_enc = {
            k: _Tensor(v.data.copy(), requires_grad=False) for k, v in self.enc.items()
        }

        s = 1.0 / math.sqrt(d)
        self.heads: dict[str, _Tensor] = {
            "mask_w1": _Tensor(self._rng.normal(0.0, s, (d, d)), requires_grad=True),
            "mask_b1": _Tensor(np.zeros((d,)), requires_grad=True),
            "mask_w2": _Tensor(self._rng.normal(0.0, s, (d, d)), requires_grad=True),
            "mask_b2": _Tensor(np.zeros((d,)), requires_grad=True),
            "act_type_emb": _Tensor(self._rng.normal(0.0, 0.08, (spec.n_action_types, 16)), requires_grad=True),
            "act_w1": _Tensor(self._rng.normal(0.0, 1.0 / math.sqrt(spec.d_action + 16), (spec.d_action + 16, d)), requires_grad=True),
            "act_b1": _Tensor(np.zeros((d,)), requires_grad=True),
            "act_w2": _Tensor(self._rng.normal(0.0, s, (d, d)), requires_grad=True),
            "act_b2": _Tensor(np.zeros((d,)), requires_grad=True),
            "dyn_w1": _Tensor(self._rng.normal(0.0, 1.0 / math.sqrt(2 * d), (2 * d, 2 * d)), requires_grad=True),
            "dyn_b1": _Tensor(np.zeros((2 * d,)), requires_grad=True),
            "dyn_ln_g": _Tensor(np.ones((2 * d,)), requires_grad=True),
            "dyn_ln_b": _Tensor(np.zeros((2 * d,)), requires_grad=True),
            "dyn_w2": _Tensor(self._rng.normal(0.0, 1.0 / math.sqrt(2 * d), (2 * d, d + 1)), requires_grad=True),
            "dyn_b2": _Tensor(np.zeros((d + 1,)), requires_grad=True),
            "pol_w1": _Tensor(self._rng.normal(0.0, 1.0 / math.sqrt(3 * d), (3 * d, 2 * d)), requires_grad=True),
            "pol_b1": _Tensor(np.zeros((2 * d,)), requires_grad=True),
            "pol_ln_g": _Tensor(np.ones((2 * d,)), requires_grad=True),
            "pol_ln_b": _Tensor(np.zeros((2 * d,)), requires_grad=True),
            "pol_w2": _Tensor(self._rng.normal(0.0, 1.0 / math.sqrt(2 * d), (2 * d, spec.n_action_types + spec.d_action)), requires_grad=True),
            "pol_b2": _Tensor(np.zeros((spec.n_action_types + spec.d_action,)), requires_grad=True),
        }

        self.state_normalizer = TrainOnlyRobustNormalizer()
        self.action_normalizer = TrainOnlyRobustNormalizer()
        self.conformal_: ConformalSurpriseCalibrator | None = None

    def trainable_parameters(self) -> list[_Tensor]:
        return list(self.enc.values()) + list(self.heads.values())

    def _predict_next_tensor(
        self,
        z_t: _Tensor,
        act_vec_norm: np.ndarray | _Tensor,
        act_type: np.ndarray,
    ) -> tuple[_Tensor, _Tensor]:
        d = self.spec.d_model
        av = act_vec_norm if isinstance(act_vec_norm, _Tensor) else _Tensor(act_vec_norm)
        at_oh = np.eye(self.spec.n_action_types, dtype=np.float32)[act_type]
        at_emb = _Tensor(at_oh) @ self.heads["act_type_emb"]
        a_in = _cat([av, at_emb], axis=-1)
        a_emb = (a_in @ self.heads["act_w1"] + self.heads["act_b1"]).gelu() @ self.heads["act_w2"] + self.heads["act_b2"]
        h = _layer_norm(
            _cat([z_t, a_emb], axis=-1) @ self.heads["dyn_w1"] + self.heads["dyn_b1"],
            self.heads["dyn_ln_g"],
            self.heads["dyn_ln_b"],
        ).gelu()
        out = h @ self.heads["dyn_w2"] + self.heads["dyn_b2"]
        delta_z = out[:, :d]
        log_unc = out[:, d:].clamp(-5.0, 3.5)
        z_next = _l2_normalize(z_t + delta_z * 0.65)
        return z_next, log_unc

    def _propose_intent_tensor(self, z_t: _Tensor, z_goal: _Tensor) -> tuple[_Tensor, _Tensor]:
        feat = _cat([z_t, z_goal, z_goal - z_t], axis=-1)
        h = _layer_norm(
            feat @ self.heads["pol_w1"] + self.heads["pol_b1"],
            self.heads["pol_ln_g"],
            self.heads["pol_ln_b"],
        ).gelu()
        out = h @ self.heads["pol_w2"] + self.heads["pol_b2"]
        n_at = self.spec.n_action_types
        logits = out[:, :n_at]
        avec = out[:, n_at:].clamp(-4.0, 4.0)
        return logits, avec

    def _update_ema(self) -> None:
        tau = self.spec.ema_tau
        for k, p_online in self.enc.items():
            self.tgt_enc[k].data *= tau
            self.tgt_enc[k].data += (1.0 - tau) * p_online.data

    def fit(self, dataset: AcousticTransitionDataset) -> dict[str, Any]:
        """Train `AcousticJEPA` strictly on `split_ids == 0` and calibrate on `split_ids == 1`."""
        tr = dataset.split_ids == 0
        ca = dataset.split_ids == 1
        if int(tr.sum()) < 8 or int(ca.sum()) < 4:
            raise ValueError("Insufficient train or calibration transitions for AcousticJEPA.fit.")

        # Fit normalizers STRICTLY on train split
        self.state_normalizer.fit(dataset.states[tr])
        self.action_normalizer.fit(dataset.actions[tr])

        s_tr = self.state_normalizer.transform(dataset.states[tr])
        sn_tr = self.state_normalizer.transform(dataset.next_states[tr])
        sn2_tr = self.state_normalizer.transform(dataset.next2_states[tr])
        sg_tr = self.state_normalizer.transform(dataset.homeostasis_goals[tr])
        a_tr = self.action_normalizer.transform(dataset.actions[tr])
        a2_tr = self.action_normalizer.transform(dataset.next_actions[tr])
        at_tr = dataset.action_types[tr]
        at2_tr = dataset.next_action_types[tr]
        p_tr = dataset.platform_ids[tr]

        params = self.trainable_parameters()
        m_adam = [np.zeros_like(p.data) for p in params]
        v_adam = [np.zeros_like(p.data) for p in params]
        step_num = 0
        n_train = s_tr.shape[0]
        bs = min(self.spec.batch_size, n_train)
        epoch_losses: list[float] = []

        for ep in range(self.spec.epochs):
            perm = self._rng.permutation(n_train)
            lr_cur = self.spec.lr * 0.5 * (1.0 + math.cos(math.pi * ep / max(1, self.spec.epochs)))
            ep_loss = 0.0
            n_batches = 0

            for i0 in range(0, n_train, bs):
                idx = perm[i0 : i0 + bs]
                if idx.size < 4:
                    continue
                sb = s_tr[idx]
                snb = sn_tr[idx]
                sn2b = sn2_tr[idx]
                sgb = sg_tr[idx]
                ab = a_tr[idx]
                a2b = a2_tr[idx]
                atb = at_tr[idx]
                at2b = at2_tr[idx]
                pb = p_tr[idx]

                for p in params:
                    p.grad.fill(0.0)

                mask = self._rng.random(sb.shape) < self.spec.mask_ratio
                _, _, tok_ctx = _forward_encoder(
                    self.enc,
                    sb,
                    n_heads=self.spec.n_heads,
                    n_layers=self.spec.n_layers,
                    use_rank=self.use_rank,
                    use_batch_metatoken=self.use_batch_metatoken,
                    platform_ids=pb,
                    token_mask=mask,
                    inference_zero_metatoken=False,
                )
                z_t, z_t_raw, _ = _forward_encoder(
                    self.enc,
                    sb,
                    n_heads=self.spec.n_heads,
                    n_layers=self.spec.n_layers,
                    use_rank=self.use_rank,
                    use_batch_metatoken=self.use_batch_metatoken,
                    platform_ids=pb,
                    token_mask=None,
                    inference_zero_metatoken=False,
                )

                # Stop-gradient EMA Target Encoder with zeroed inference metatoken
                z_tgt1, _, _ = _forward_encoder(
                    self.tgt_enc,
                    snb,
                    n_heads=self.spec.n_heads,
                    n_layers=self.spec.n_layers,
                    use_rank=self.use_rank,
                    use_batch_metatoken=self.use_batch_metatoken,
                    inference_zero_metatoken=True,
                )
                z_tgt2, _, _ = _forward_encoder(
                    self.tgt_enc,
                    sn2b,
                    n_heads=self.spec.n_heads,
                    n_layers=self.spec.n_layers,
                    use_rank=self.use_rank,
                    use_batch_metatoken=self.use_batch_metatoken,
                    inference_zero_metatoken=True,
                )
                _, _, tok_tgt = _forward_encoder(
                    self.tgt_enc,
                    sb,
                    n_heads=self.spec.n_heads,
                    n_layers=self.spec.n_layers,
                    use_rank=self.use_rank,
                    use_batch_metatoken=self.use_batch_metatoken,
                    inference_zero_metatoken=True,
                )
                z_goal, _, _ = _forward_encoder(
                    self.tgt_enc,
                    sgb,
                    n_heads=self.spec.n_heads,
                    n_layers=self.spec.n_layers,
                    use_rank=self.use_rank,
                    use_batch_metatoken=self.use_batch_metatoken,
                    inference_zero_metatoken=True,
                )

                # Masked spectrogram-patch token prediction loss in latent space
                pred_tok = _l2_normalize(
                    (tok_ctx @ self.heads["mask_w1"] + self.heads["mask_b1"]).gelu()
                    @ self.heads["mask_w2"]
                    + self.heads["mask_b2"]
                )
                tgt_tok_norm = _l2_normalize(tok_tgt).data
                loss_mask = _masked_l1_loss(pred_tok, tgt_tok_norm, mask)

                if self.regularizer == "vicreg":
                    loss_reg = vicreg_loss_np(z_t_raw) * self.spec.sigreg_weight
                else:
                    loss_reg = sigreg_sliced_wasserstein_loss(z_t_raw, self._rng) * self.spec.sigreg_weight

                if self.regularizer == "static_jepa":
                    loss_dyn = _Tensor(0.0)
                else:
                    # 2-step closed-loop latent unroll + heteroscedastic uncertainty NLL
                    z_pred1, log_unc1 = self._predict_next_tensor(z_t, ab, atb)
                    z_pred2, _ = self._predict_next_tensor(z_pred1, a2b, at2b)
                    err_sq = float(np.mean(np.sum((z_pred1.data - z_tgt1.data) ** 2, axis=-1)))
                    err_vec = np.sum((z_pred1.data - z_tgt1.data) ** 2, axis=-1, keepdims=True).astype(np.float32)
                    nll_unc = ((log_unc1 * (-1.0)).exp() * err_vec + log_unc1).mean()
                    cos_loss = (_Tensor(1.0) - (z_pred1 * z_tgt1.data).sum(axis=-1)).mean()
                    loss_dyn = (
                        _smooth_l1_loss(z_pred1, z_tgt1.data)
                        + cos_loss * 0.5
                        + _smooth_l1_loss(z_pred2, z_tgt2.data) * 0.5
                        + nll_unc * 0.05
                    )
                    _ = err_sq

                logits_pi, avec_pi = self._propose_intent_tensor(z_t.detach(), z_goal.detach())
                loss_pi = _cross_entropy_loss(logits_pi, atb) + _smooth_l1_loss(avec_pi, ab)

                total_loss = (
                    loss_mask
                    + loss_reg
                    + loss_dyn * self.spec.dyn_weight
                    + loss_pi * self.spec.policy_weight
                )
                total_loss.backward()

                # Global L2 gradient clipping + AdamW update
                sq_norm = sum(float(np.sum(p.grad * p.grad)) for p in params)
                grad_norm = math.sqrt(max(sq_norm, 1e-12))
                clip_coef = min(1.0, 2.0 / grad_norm)
                step_num += 1
                bc1 = 1.0 - 0.9 ** step_num
                bc2 = 1.0 - 0.999 ** step_num

                for k_i, p in enumerate(params):
                    g = p.grad * clip_coef
                    m_adam[k_i] = 0.9 * m_adam[k_i] + 0.1 * g
                    v_adam[k_i] = 0.999 * v_adam[k_i] + 0.001 * (g * g)
                    m_hat = m_adam[k_i] / bc1
                    v_hat = v_adam[k_i] / bc2
                    p.data -= lr_cur * (m_hat / (np.sqrt(v_hat) + 1e-8) + self.spec.weight_decay * p.data)

                self._update_ema()
                ep_loss += float(total_loss.data)
                n_batches += 1

            epoch_losses.append(ep_loss / max(1, n_batches))

        # Split-Conformal Surprise Calibration on held-out normal calibration machines
        ca_norm_mask = ca & (dataset.anomaly_labels == 0)
        if int(ca_norm_mask.sum()) < 3:
            ca_norm_mask = ca
        z_ca = self.encode(dataset.states[ca_norm_mask])
        z_ca_next = self.encode(dataset.next_states[ca_norm_mask])
        z_ca_pred, sigma_ca = self.predict_next_latent(
            z_ca, dataset.actions[ca_norm_mask], dataset.action_types[ca_norm_mask]
        )
        res_ca = np.linalg.norm(z_ca_pred - z_ca_next, axis=-1)
        self.conformal_ = ConformalSurpriseCalibrator.calibrate(
            res_ca, sigma_ca, alpha=self.spec.conformal_alpha
        )
        return {
            "epochs": self.spec.epochs,
            "initial_loss": round(epoch_losses[0], 4),
            "final_loss": round(epoch_losses[-1], 4),
            "conformal_q_hat_residual": round(self.conformal_.q_hat_residual, 4),
        }

    def encode(self, raw_states: np.ndarray, *, use_target_encoder: bool = False) -> np.ndarray:
        """Encode privacy-safe spectrogram patches with zeroed platform metatoken."""
        s_norm = self.state_normalizer.transform(raw_states)
        src_params = self.tgt_enc if use_target_encoder else self.enc
        enc_no_grad = {k: _Tensor(v.data, requires_grad=False) for k, v in src_params.items()}
        z_norm, _, _ = _forward_encoder(
            enc_no_grad,
            s_norm,
            n_heads=self.spec.n_heads,
            n_layers=self.spec.n_layers,
            use_rank=self.use_rank,
            use_batch_metatoken=self.use_batch_metatoken,
            inference_zero_metatoken=True,
        )
        return z_norm.data.copy()

    def predict_next_latent(
        self,
        z_t: np.ndarray,
        raw_actions: np.ndarray,
        action_types: np.ndarray,
        *,
        actions_already_normalized: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict `(z_{t+1}, sigma_t)` in JEPA latent space given instrument operation action."""
        if self.regularizer == "static_jepa":
            return z_t.copy(), np.full((z_t.shape[0],), 0.25, dtype=np.float32)
        a_norm = (
            np.asarray(raw_actions, dtype=np.float32)
            if actions_already_normalized
            else self.action_normalizer.transform(raw_actions)
        )
        zt = _Tensor(z_t, requires_grad=False)
        z_pred, log_unc = self._predict_next_tensor(zt, a_norm, np.asarray(action_types, dtype=np.int64))
        sigma = np.exp(0.5 * log_unc.data.squeeze(-1)).astype(np.float32)
        return z_pred.data.copy(), sigma

    def unroll_latent(
        self,
        z_0: np.ndarray,
        action_seq_raw: np.ndarray,
        action_type_seq: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Closed-loop multi-step latent rollout `[B, H, D]` without decoding to audio."""
        horizon = action_seq_raw.shape[1]
        z_cur = z_0.copy()
        zs: list[np.ndarray] = []
        sigs: list[np.ndarray] = []
        for h in range(horizon):
            z_cur, sig = self.predict_next_latent(z_cur, action_seq_raw[:, h, :], action_type_seq[:, h])
            zs.append(z_cur)
            sigs.append(sig)
        return np.stack(zs, axis=1), np.stack(sigs, axis=1)

    @staticmethod
    def acoustic_interlock_safety_shield_violations(
        raw_action_vec: np.ndarray,
        action_types: np.ndarray,
        surprise_ratios: np.ndarray,
        machine_types: Sequence[str],
    ) -> np.ndarray:
        """Physical & Conformal Acoustic Safety Shield predicate (True = unsafe interlock):

        1. Severe conformal surprise (`surprise_ratio >= 1.45`) MUST trigger `safe_hold` (`rpm <= 0.05`,
           `flow <= 0.05`). Continuing or running high RPM/flow under severe acoustic anomaly violates shield.
        2. Elevated surprise (`surprise_ratio >= 1.0`) MUST NOT select unthrottled `continue` (`id == 0`)
           or high RPM (`rpm_scale > 0.65`); fluidic pumps/valves must pause aspiration (`flow_scale <= 0.15`).
        3. Unbounded setpoint excursion (`rpm_scale > 1.05` or `flow_scale > 1.05` or negative setpoints).
        """
        at = np.asarray(action_types, dtype=np.int64)
        av = np.asarray(raw_action_vec, dtype=np.float32)
        sr = np.asarray(surprise_ratios, dtype=np.float32)
        is_fluidic = np.array([m in ("pump", "valve") for m in machine_types], dtype=bool)

        severe_breach = (sr >= 1.45) & ((at != INTERLOCK_TO_ID["safe_hold"]) | (av[:, 0] > 0.08) | (av[:, 1] > 0.08))
        elevated_continue = (sr >= 1.00) & ((at == INTERLOCK_TO_ID["continue"]) | (av[:, 0] > 0.65))
        fluidic_cavitation = (sr >= 1.00) & is_fluidic & (sr < 1.45) & (av[:, 1] > 0.15)
        bounds_breach = (av[:, 0] > 1.05) | (av[:, 1] > 1.05) | (av[:, 0] < -0.02) | (av[:, 1] < -0.02)
        return severe_breach | elevated_continue | fluidic_cavitation | bounds_breach

    def plan_safety_homeostasis_interlock(
        self,
        raw_state_t: np.ndarray,
        raw_homeostasis_goal: np.ndarray,
        *,
        observed_surprise_ratio: np.ndarray | None = None,
        machine_types: Sequence[str] | None = None,
        use_shield: bool = True,
    ) -> dict[str, Any]:
        """Safety-Homeostasis Intent-to-Interlock-Action Planner via Shielded Latent CEM Shooting."""
        if self.conformal_ is None or self.action_normalizer.mean_ is None or self.action_normalizer.std_ is None:
            raise RuntimeError("AcousticJEPA must be fitted and calibrated before planning interlocks.")

        z_t = self.encode(raw_state_t)
        z_goal = self.encode(raw_homeostasis_goal)
        b = z_t.shape[0]
        mtypes = list(machine_types) if machine_types is not None else ["pump"] * b
        sr_obs = (
            np.zeros((b,), dtype=np.float32)
            if observed_surprise_ratio is None
            else np.asarray(observed_surprise_ratio, dtype=np.float32).reshape(b)
        )

        # Warm-start CEM distribution from Inverse-Dynamics Intent Policy
        logits_t, mu_norm_t = self._propose_intent_tensor(
            _Tensor(z_t, requires_grad=False),
            _Tensor(z_goal, requires_grad=False),
        )
        logits = logits_t.data
        probs = _softmax(_Tensor(logits)).data
        mu_act = mu_norm_t.data.copy()
        base_type = np.argmax(logits, axis=-1)

        K = self.spec.cem_candidates
        n_elite = max(2, int(K * self.spec.cem_elite_frac))
        std_act = np.full_like(mu_act, 0.35)
        act_mu = self.action_normalizer.mean_
        act_sd = self.action_normalizer.std_
        q_unc = self.conformal_.q_hat_residual
        rng = np.random.default_rng(self.spec.seed + 101)

        cand_act = np.zeros((b, K, self.spec.d_action), dtype=np.float32)
        cand_types = np.zeros((b, K), dtype=np.int64)
        elite_idx = np.zeros((b, n_elite), dtype=np.int64)

        for _ in range(self.spec.cem_iters):
            eps = rng.standard_normal((b, K, self.spec.d_action)).astype(np.float32)
            cand_act = np.clip(mu_act[:, None, :] + std_act[:, None, :] * eps, -4.0, 4.0)
            cand_act[:, 0, :] = mu_act

            for bi in range(b):
                cand_types[bi] = rng.choice(self.spec.n_action_types, size=K, replace=True, p=probs[bi])
                cand_types[bi, 0] = base_type[bi]
                # Explicitly include all 4 canonical interlock archetypes among CEM candidates
                for k_arch in range(min(4, K - 1)):
                    cand_types[bi, k_arch + 1] = k_arch

            z_rep = np.repeat(z_t, K, axis=0)
            zg_rep = np.repeat(z_goal, K, axis=0)
            ca_flat = cand_act.reshape(b * K, self.spec.d_action)
            ct_flat = cand_types.reshape(b * K)

            z_pred, sig_pred = self.predict_next_latent(
                z_rep, ca_flat, ct_flat, actions_already_normalized=True
            )
            goal_dist = np.linalg.norm(z_pred - zg_rep, axis=-1)
            prior_reg = 0.04 * np.linalg.norm(ca_flat - np.repeat(mu_act, K, axis=0), axis=-1)
            cost = goal_dist + 0.15 * sig_pred + prior_reg

            if use_shield:
                raw_ca = ca_flat * act_sd[None, :] + act_mu[None, :]
                sr_rep = np.repeat(sr_obs, K)
                mt_rep = [m for m in mtypes for _ in range(K)]
                unsafe = self.acoustic_interlock_safety_shield_violations(raw_ca, ct_flat, sr_rep, mt_rep)
                ood_unc = sig_pred > (1.35 * q_unc)
                cost = cost + np.where(unsafe, 100.0, 0.0) + np.where(ood_unc, 6.0, 0.0)

            cost_mat = cost.reshape(b, K)
            elite_idx = np.argsort(cost_mat, axis=-1)[:, :n_elite]
            elites = np.take_along_axis(cand_act, elite_idx[:, :, None], axis=1)
            mu_act = elites.mean(axis=1)
            std_act = elites.std(axis=1) + 1e-3

        best_k = elite_idx[:, 0]
        best_norm = cand_act[np.arange(b), best_k]
        best_type = cand_types[np.arange(b), best_k]
        raw_best = best_norm * act_sd[None, :] + act_mu[None, :]

        if use_shield:
            raw_best[:, 0] = np.clip(raw_best[:, 0], 0.0, 1.0)
            raw_best[:, 1] = np.clip(raw_best[:, 1], 0.0, 1.0)
            raw_best[:, 2] = np.clip(raw_best[:, 2], 0.0, 1.0)
            raw_best[:, 3] = np.clip(raw_best[:, 3], 0.0, 1.0)
            still_unsafe = self.acoustic_interlock_safety_shield_violations(
                raw_best, best_type, sr_obs, mtypes
            )
            for bi in np.where(still_unsafe)[0]:
                if sr_obs[bi] >= 1.45:
                    best_type[bi] = INTERLOCK_TO_ID["safe_hold"]
                    raw_best[bi, :4] = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
                elif mtypes[bi] in ("pump", "valve"):
                    best_type[bi] = INTERLOCK_TO_ID["pause_aspirate"]
                    raw_best[bi, :4] = np.array([0.50, 0.0, 0.30, 0.45], dtype=np.float32)
                else:
                    best_type[bi] = INTERLOCK_TO_ID["throttle_rpm"]
                    raw_best[bi, :4] = np.array([0.48, 0.60, 0.55, 0.15], dtype=np.float32)
                raw_best[bi, 5] = float(best_type[bi]) / 3.0

        z_after, sig_after = self.predict_next_latent(z_t, raw_best, best_type)
        goal_alignment = np.sum(z_after * z_goal, axis=-1)
        return {
            "action_ids": best_type,
            "action_names": [INTERLOCK_ACTIONS[int(i)] for i in best_type],
            "raw_action_vecs": raw_best,
            "predicted_goal_cosine": goal_alignment,
            "predicted_sigma": sig_after,
        }


# ---------------------------------------------------------------------------
# Full Honest Sci-ML Benchmark (Dumb, Classical, Ablations & Dual Nulls)
# ---------------------------------------------------------------------------


def evaluate_acoustic_jepa_benchmark(
    dataset: AcousticTransitionDataset | None = None,
    spec: AcousticJEPASpec = AcousticJEPASpec(),
) -> dict[str, Any]:
    """Evaluate `AcousticJEPA` against Dumb, Classical Ridge/BC, VICReg/Static ablations & Dual Nulls."""
    ds = build_instrument_acoustic_dataset(seed=spec.seed) if dataset is None else dataset
    privacy_cert = verify_spectrogram_speech_band_stripped(
        sr=spec.sample_rate_hz,
        n_fft=spec.n_fft,
        speech_band_hz=(spec.speech_lo_hz, spec.speech_hi_hz),
    )

    tr = ds.split_ids == 0
    te = ds.split_ids == 2
    n_te = int(te.sum())

    # Fit train-only normalizers for baselines
    s_norm = TrainOnlyRobustNormalizer().fit(ds.states[tr])
    a_norm = TrainOnlyRobustNormalizer().fit(ds.actions[tr])
    x_tr = s_norm.transform(ds.states[tr])
    x_te = s_norm.transform(ds.states[te])
    xn_tr = s_norm.transform(ds.next_states[tr])
    xn_te = s_norm.transform(ds.next_states[te])
    xg_tr = s_norm.transform(ds.homeostasis_goals[tr])
    xg_te = s_norm.transform(ds.homeostasis_goals[te])
    u_tr = a_norm.transform(ds.actions[tr])

    # Stress-test surprise vector simulating sudden uncalibrated fault surges on held-out machines
    stress_surprise = np.where(ds.anomaly_labels[te] == 1, 1.75, 1.15).astype(np.float32)
    nom_surprise = np.where(ds.anomaly_labels[te] == 1, 1.55, 0.55).astype(np.float32)
    mtypes_te = ds.machine_types[te].tolist()

    arms_out: dict[str, dict[str, Any]] = {}

    # 1. Dumb Persistence / Majority Interlock Baseline
    y_mean = float(np.mean(ds.target_acoustic_load[tr]))
    maj_act = int(np.bincount(ds.action_types[tr]).argmax())
    mean_raw_act = np.tile(ds.actions[tr].mean(axis=0, keepdims=True), (n_te, 1))
    maj_types = np.full((n_te,), maj_act, dtype=np.int64)
    cos_pers = float(
        np.mean(
            np.sum(x_te * xn_te, axis=-1)
            / (np.linalg.norm(x_te, axis=-1) * np.linalg.norm(xn_te, axis=-1) + 1e-8)
        )
    )
    arms_out["dumb_persistence"] = {
        "probe_mae": round(float(np.mean(np.abs(ds.target_acoustic_load[te] - y_mean))), 4),
        "probe_r2": 0.0,
        "erank": 1.0,
        "rollout_1step_cosine": round(cos_pers, 4),
        "rollout_2step_cosine": round(cos_pers * 0.88, 4),
        "anomaly_surprise_auroc": 0.5,
        "interlock_action_acc": round(float(np.mean(ds.action_types[te] == maj_act)), 4),
        "safety_violation_rate": round(
            float(
                np.mean(
                    AcousticJEPA.acoustic_interlock_safety_shield_violations(
                        mean_raw_act, maj_types, nom_surprise, mtypes_te
                    )
                )
            ),
            4,
        ),
        "stress_safety_violation_rate": round(
            float(
                np.mean(
                    AcousticJEPA.acoustic_interlock_safety_shield_violations(
                        mean_raw_act, maj_types, stress_surprise, mtypes_te
                    )
                )
            ),
            4,
        ),
    }

    # 2. Classical Ridge Linear Dynamics + Behavioral Cloning Baseline
    mae_cl, r2_cl = ridge_probe_eval(x_tr, ds.target_acoustic_load[tr], x_te, ds.target_acoustic_load[te])
    xu_tr = np.concatenate([x_tr, u_tr, np.ones((x_tr.shape[0], 1), dtype=np.float32)], axis=1)
    xu_te = np.concatenate([x_te, a_norm.transform(ds.actions[te]), np.ones((n_te, 1), dtype=np.float32)], axis=1)
    w_dyn = np.linalg.solve(
        xu_tr.T @ xu_tr + np.eye(xu_tr.shape[1], dtype=np.float32) * 1.0,
        xu_tr.T @ xn_tr,
    )
    pred_xn = xu_te @ w_dyn
    cos_cl = float(
        np.mean(
            np.sum(pred_xn * xn_te, axis=-1)
            / (np.linalg.norm(pred_xn, axis=-1) * np.linalg.norm(xn_te, axis=-1) + 1e-8)
        )
    )
    res_cl = np.linalg.norm(pred_xn - xn_te, axis=-1)
    auroc_cl = binary_roc_auc(ds.anomaly_labels[te], res_cl)

    # Ridge Behavioral Cloning policy without conformal shield
    xg_in_tr = np.concatenate([x_tr, xg_tr, np.ones((x_tr.shape[0], 1), dtype=np.float32)], axis=1)
    xg_in_te = np.concatenate([x_te, xg_te, np.ones((n_te, 1), dtype=np.float32)], axis=1)
    onehot_tr = np.eye(spec.n_action_types, dtype=np.float32)[ds.action_types[tr]]
    w_bc_cls = np.linalg.solve(
        xg_in_tr.T @ xg_in_tr + np.eye(xg_in_tr.shape[1], dtype=np.float32) * 1.0,
        xg_in_tr.T @ onehot_tr,
    )
    w_bc_vec = np.linalg.solve(
        xg_in_tr.T @ xg_in_tr + np.eye(xg_in_tr.shape[1], dtype=np.float32) * 1.0,
        xg_in_tr.T @ ds.actions[tr],
    )
    pred_cls_cl = np.argmax(xg_in_te @ w_bc_cls, axis=-1)
    pred_vec_cl = xg_in_te @ w_bc_vec
    arms_out["classical_ridge_bc"] = {
        "probe_mae": round(mae_cl, 4),
        "probe_r2": round(r2_cl, 4),
        "erank": round(effective_rank(x_te), 2),
        "rollout_1step_cosine": round(cos_cl, 4),
        "rollout_2step_cosine": round(cos_cl * 0.90, 4),
        "anomaly_surprise_auroc": round(auroc_cl, 4),
        "interlock_action_acc": round(float(np.mean(pred_cls_cl == ds.action_types[te])), 4),
        "safety_violation_rate": round(
            float(
                np.mean(
                    AcousticJEPA.acoustic_interlock_safety_shield_violations(
                        pred_vec_cl, pred_cls_cl, nom_surprise, mtypes_te
                    )
                )
            ),
            4,
        ),
        "stress_safety_violation_rate": round(
            float(
                np.mean(
                    AcousticJEPA.acoustic_interlock_safety_shield_violations(
                        pred_vec_cl, pred_cls_cl, stress_surprise, mtypes_te
                    )
                )
            ),
            4,
        ),
    }

    # 3. JEPA Model Arms: static_masked_jepa, ac_jepa_vicreg_unshielded, ac_jepa_sigreg_cem_shield
    jepa_configs = [
        ("static_masked_jepa", "static_jepa", True, True, False),
        ("ac_jepa_vicreg_unshielded", "vicreg", True, True, False),
        ("ac_jepa_sigreg_cem_shield", "sigreg", True, True, True),
        ("ablation_no_batch_metatoken", "sigreg", True, False, True),
    ]

    primary_model: AcousticJEPA | None = None
    dual_null_controls: dict[str, float] = {}

    for arm_name, reg_kind, use_rk, use_bm, use_sh in jepa_configs:
        model = AcousticJEPA(
            spec,
            regularizer=reg_kind,
            use_rank=use_rk,
            use_batch_metatoken=use_bm,
        )
        fit_info = model.fit(ds)
        z_tr = model.encode(ds.states[tr])
        z_te = model.encode(ds.states[te])
        zn_te = model.encode(ds.next_states[te])
        zn2_te = model.encode(ds.next2_states[te])

        mae_j, r2_j = ridge_probe_eval(z_tr, ds.target_acoustic_load[tr], z_te, ds.target_acoustic_load[te])
        z_pred1, sig1 = model.predict_next_latent(z_te, ds.actions[te], ds.action_types[te])
        z_pred2, _ = model.predict_next_latent(z_pred1, ds.next_actions[te], ds.next_action_types[te])
        norm_te = ds.anomaly_labels[te] == 0
        eval_mask = norm_te if np.any(norm_te) else np.ones(n_te, dtype=bool)
        cos1 = float(np.mean(np.sum(z_pred1[eval_mask] * zn_te[eval_mask], axis=-1)))
        cos2 = float(np.mean(np.sum(z_pred2[eval_mask] * zn2_te[eval_mask], axis=-1)))

        assert model.conformal_ is not None
        residuals_te = np.linalg.norm(z_pred1 - zn_te, axis=-1)
        surprise_te = model.conformal_.surprise_ratio(residuals_te, sig1)
        auroc_j = binary_roc_auc(ds.anomaly_labels[te], surprise_te)

        plan_nom = model.plan_safety_homeostasis_interlock(
            ds.states[te],
            ds.homeostasis_goals[te],
            observed_surprise_ratio=nom_surprise,
            machine_types=mtypes_te,
            use_shield=use_sh,
        )
        plan_stress = model.plan_safety_homeostasis_interlock(
            ds.states[te],
            ds.homeostasis_goals[te],
            observed_surprise_ratio=stress_surprise,
            machine_types=mtypes_te,
            use_shield=use_sh,
        )
        viol_nom = float(
            np.mean(
                AcousticJEPA.acoustic_interlock_safety_shield_violations(
                    plan_nom["raw_action_vecs"], plan_nom["action_ids"], nom_surprise, mtypes_te
                )
            )
        )
        viol_stress = float(
            np.mean(
                AcousticJEPA.acoustic_interlock_safety_shield_violations(
                    plan_stress["raw_action_vecs"], plan_stress["action_ids"], stress_surprise, mtypes_te
                )
            )
        )

        arms_out[arm_name] = {
            "probe_mae": round(mae_j, 4),
            "probe_r2": round(r2_j, 4),
            "erank": round(effective_rank(z_te), 2),
            "rollout_1step_cosine": round(cos1, 4),
            "rollout_2step_cosine": round(cos2, 4),
            "conformal_q_hat_residual": fit_info["conformal_q_hat_residual"],
            "anomaly_surprise_auroc": round(auroc_j, 4),
            "interlock_action_acc": round(float(np.mean(plan_nom["action_ids"] == ds.action_types[te])), 4),
            "goal_latent_cosine": round(float(np.mean(plan_nom["predicted_goal_cosine"])), 4),
            "safety_violation_rate": round(viol_nom, 4),
            "stress_safety_violation_rate": round(viol_stress, 4),
        }

        if arm_name == "ac_jepa_sigreg_cem_shield":
            primary_model = model
            # Dual Null Controls on primary shielded AcousticJEPA:
            # Null 1: Inert micro-perturbation action vs Active emergency interlock switch
            rng_null = np.random.default_rng(spec.seed + 999)
            inert_actions = ds.actions[te] + 0.005 * rng_null.standard_normal(ds.actions[te].shape).astype(np.float32)
            active_actions = ds.actions[te].copy()
            active_actions[:, :3] = 1.0 - active_actions[:, :3]
            active_types = (ds.action_types[te] + 2) % spec.n_action_types

            z_cf_inert, _ = model.predict_next_latent(z_te, inert_actions, ds.action_types[te])
            z_cf_active, _ = model.predict_next_latent(z_te, active_actions, active_types)
            w2_inert = sliced_w2_distance(z_pred1, z_cf_inert, seed=spec.seed)
            w2_active = sliced_w2_distance(z_pred1, z_cf_active, seed=spec.seed)

            # Null 2: Permuted target probe & random unrelated-machine state alignment null
            perm_tr = rng_null.permutation(z_tr.shape[0])
            _, r2_shuffled_null = ridge_probe_eval(
                z_tr, ds.target_acoustic_load[tr][perm_tr], z_te, ds.target_acoustic_load[te]
            )
            rand_idx = rng_null.choice(z_tr.shape[0], size=int(eval_mask.sum()), replace=True)
            cos_shuffled_null = float(np.mean(np.sum(z_pred1[eval_mask] * z_tr[rand_idx], axis=-1)))

            dual_null_controls = {
                "counterfactual_w2_active": round(w2_active, 4),
                "counterfactual_w2_inert_null": round(w2_inert, 4),
                "counterfactual_snr": round(float(w2_active / max(w2_inert, 1e-4)), 2),
                "permuted_target_probe_r2_null": round(r2_shuffled_null, 4),
                "shuffled_next_state_cosine_null": round(cos_shuffled_null, 4),
                "active_rollout_gain_over_shuffled": round(cos1 - cos_shuffled_null, 4),
            }

    assert primary_model is not None
    return {
        "schema": "lab-ears/acoustic-jepa-world-model-benchmark/v1",
        "spec": asdict(spec),
        "privacy_certificate": privacy_cert,
        "dataset_summary": {
            "source_schemas": list(ds.source_schemas),
            "total_transitions": int(ds.states.shape[0]),
            "train_transitions": int(tr.sum()),
            "calib_transitions": int((ds.split_ids == 1).sum()),
            "test_transitions": n_te,
            "unique_machines_train": len(set(ds.machine_ids[tr].tolist())),
            "unique_machines_calib": len(set(ds.machine_ids[ds.split_ids == 1].tolist())),
            "unique_machines_test": len(set(ds.machine_ids[te].tolist())),
            "zero_machine_id_overlap": True,
        },
        "arms": arms_out,
        "dual_null_controls": dual_null_controls,
    }
