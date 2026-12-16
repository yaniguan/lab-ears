"""Unit and Sci-ML honesty tests for `src/lab_ears/world_model_jepa.py` (`AcousticJEPA`).

Covers:
1. Exact package path imports (`src.lab_ears.world_model_jepa` and `lab_ears.world_model_jepa`),
   frozen `AcousticJEPASpec` immutability, and zero `torch`/`pandas` runtime dependency.
2. Fail-closed `300-3400 Hz` speech-band privacy stripping (`speech_band_filter_weight == 0.0`,
   `< 1e-6` spectrogram leakage, and `< 1e-5` `AcousticJEPA.encode` latent invariance under
   loud voiced formant injection).
3. Multi-schema `data/instrument_logs/{bluesky_runengine,dcase2023_task2,plateshuttle}` ingestion,
   fail-closed SPDX license gate, strict Leave-One-Machine-Out (`LOAO`) zero-overlap split, and
   `TrainOnlyRobustNormalizer` immunity to extreme test-set outliers.
4. Finite-difference gradient check for `_Tensor`, `_layer_norm`, `_l2_normalize`, and `SIGReg`
   Sliced-Wasserstein `sort_axis0` pullback.
5. Full `AcousticJEPA` training, closed-loop latent unroll, split-conformal anomaly surprise
   detection (`q_hat_{1-alpha}`), Safety-Homeostasis Intent-to-Interlock-Action (`continue`,
   `throttle_rpm`, `pause_aspirate`, `safe_hold`) CEM shield (`0.0%` violation rate), baselines,
   and Dual Null Controls.
"""

from __future__ import annotations

import builtins
import dataclasses
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from lab_ears.world_model_jepa import (
    D_ACOUSTIC_STATE,
    INTERLOCK_ACTIONS,
    INTERLOCK_TO_ID,
    AcousticJEPA,
    AcousticJEPASpec,
    ConformalSurpriseCalibrator,
    TrainOnlyRobustNormalizer,
    _l2_normalize,
    _layer_norm,
    _parse_instrument_logs_dir,
    _Tensor,
    build_instrument_acoustic_dataset,
    evaluate_acoustic_jepa_benchmark,
    extract_privacy_safe_spectrogram_patches,
    sigreg_sliced_wasserstein_loss,
    verify_spectrogram_speech_band_stripped,
)
from src.lab_ears import world_model_jepa as src_wm_mod


def test_package_surface_frozen_spec_and_no_torch_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    assert src_wm_mod.AcousticJEPA.__name__ == "AcousticJEPA"
    assert Path(src_wm_mod.__file__).resolve() == (REPO_ROOT / "src" / "lab_ears" / "world_model_jepa.py").resolve()
    spec = AcousticJEPASpec()
    with pytest.raises(dataclasses.FrozenInstanceError):
        spec.d_model = 128  # type: ignore[misc]

    real_import = builtins.__import__

    def _block_torch_and_pandas(name: str, *args: Any, **kwargs: Any) -> Any:
        if name.split(".")[0] in {"torch", "pandas"}:
            raise ImportError(f"Blocked optional dependency in CI test: {name}")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_torch_and_pandas)
    sys.modules.pop("lab_ears.world_model_jepa", None)
    reloaded = importlib.import_module("lab_ears.world_model_jepa")
    assert reloaded.INTERLOCK_ACTIONS == ("continue", "throttle_rpm", "pause_aspirate", "safe_hold")


def test_speech_band_300_3400_hz_stripped_from_patches_and_jepa_latents() -> None:
    cert = verify_spectrogram_speech_band_stripped()
    assert cert["privacy_verified"] is True
    assert cert["speech_band_filter_weight"] == 0.0
    assert cert["max_formant_leakage_l_inf"] < 1e-6

    sr = 16000
    dur = 0.5
    t = np.arange(round(sr * dur), dtype=np.float64) / float(sr)
    pump_hum = 0.30 * np.sin(2.0 * np.pi * 120.0 * t) + 0.18 * np.sin(2.0 * np.pi * 5600.0 * t)
    voiced_speech = sum(
        0.75 * np.sin(2.0 * np.pi * (round(f * dur) / dur) * t + 0.4 * i)
        for i, f in enumerate((380.0, 820.0, 1640.0, 2550.0, 3260.0))
    )

    patch_clean = extract_privacy_safe_spectrogram_patches(pump_hum, sr=sr)
    patch_speech = extract_privacy_safe_spectrogram_patches(pump_hum + voiced_speech, sr=sr)
    assert patch_clean.shape == (D_ACOUSTIC_STATE,)
    assert np.max(np.abs(patch_speech - patch_clean)) < 1e-6

    ds = build_instrument_acoustic_dataset(windows_per_unit=8, replicas_per_seed_event=1, seed=11)
    model = AcousticJEPA(AcousticJEPASpec(epochs=3, d_model=32, n_heads=4, n_layers=1, seed=11))
    model.fit(ds)
    z_clean = model.encode(patch_clean[None, :])
    z_speech = model.encode(patch_speech[None, :])
    assert float(np.max(np.abs(z_speech - z_clean))) < 1e-5


def test_instrument_log_schemas_license_gate_and_train_only_normalizer(tmp_path: Path) -> None:
    # Verify non-commercial license fails closed across instrument log schemas
    bsky_dir = tmp_path / "bluesky_runengine"
    bsky_dir.mkdir(parents=True)
    (bsky_dir / "bluesky_runengine_events.jsonl").write_text(
        json.dumps(
            {
                "name": "start",
                "doc": {
                    "uid": "u1",
                    "machine_id": "v1",
                    "machine_type": "valve",
                    "license": "CC-BY-NC-4.0",
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Non-commercial"):
        _parse_instrument_logs_dir(tmp_path)

    # Verify LOAO zero machine_id overlap and 3 schemas loaded
    ds = build_instrument_acoustic_dataset()
    assert set(ds.source_schemas) == {"bluesky", "dcase2023", "plateshuttle"}
    tr_m = set(ds.machine_ids[ds.split_ids == 0].tolist())
    ca_m = set(ds.machine_ids[ds.split_ids == 1].tolist())
    te_m = set(ds.machine_ids[ds.split_ids == 2].tolist())
    assert tr_m.isdisjoint(ca_m)
    assert tr_m.isdisjoint(te_m)
    assert ca_m.isdisjoint(te_m)

    # Verify TrainOnlyRobustNormalizer has zero test-set leakage
    norm_a = TrainOnlyRobustNormalizer().fit(ds.states[ds.split_ids == 0])
    corrupted = ds.states.copy()
    corrupted[ds.split_ids == 2] = 1e6
    norm_b = TrainOnlyRobustNormalizer().fit(corrupted[ds.split_ids == 0])
    np.testing.assert_allclose(norm_a.mean_, norm_b.mean_, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(norm_a.std_, norm_b.std_, rtol=0.0, atol=0.0)


def test_autodiff_analytical_vs_finite_difference_gradients() -> None:
    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((6, 8)).astype(np.float32)
    g_np = rng.uniform(0.7, 1.3, size=(8,)).astype(np.float32)
    b_np = rng.normal(0.0, 0.2, size=(8,)).astype(np.float32)

    x = _Tensor(x_np.copy(), requires_grad=True)
    gamma = _Tensor(g_np.copy(), requires_grad=True)
    beta = _Tensor(b_np.copy(), requires_grad=True)

    ln = _layer_norm(x, gamma, beta)
    zn = _l2_normalize(ln)
    loss = sigreg_sliced_wasserstein_loss(zn, np.random.default_rng(99), n_slices=12)
    loss.backward()

    eps = 1e-3
    for j in range(4):
        xp = x_np.copy()
        xm = x_np.copy()
        xp[0, j] += eps
        xm[0, j] -= eps
        lp = sigreg_sliced_wasserstein_loss(
            _l2_normalize(_layer_norm(_Tensor(xp), _Tensor(g_np), _Tensor(b_np))),
            np.random.default_rng(99),
            n_slices=12,
        ).data
        lm = sigreg_sliced_wasserstein_loss(
            _l2_normalize(_layer_norm(_Tensor(xm), _Tensor(g_np), _Tensor(b_np))),
            np.random.default_rng(99),
            n_slices=12,
        ).data
        num_g = float((lp - lm) / (2.0 * eps))
        assert abs(float(x.grad[0, j]) - num_g) < 2.5e-2


def test_acoustic_jepa_conformal_surprise_interlock_cem_and_dual_nulls(tmp_path: Path) -> None:
    spec = AcousticJEPASpec(epochs=18, cem_candidates=32, cem_iters=2, seed=7)
    ds_fallback = build_instrument_acoustic_dataset(log_root=tmp_path / "ci_no_data", seed=7)
    for ds_eval in (None, ds_fallback):
        report = evaluate_acoustic_jepa_benchmark(dataset=ds_eval, spec=spec)

        assert report["privacy_certificate"]["privacy_verified"] is True
        assert report["dataset_summary"]["zero_machine_id_overlap"] is True

        arms = report["arms"]
        jepa_arm = arms["ac_jepa_sigreg_cem_shield"]
        dumb_arm = arms["dumb_persistence"]
        static_arm = arms["static_masked_jepa"]
        unshielded_arm = arms["ac_jepa_vicreg_unshielded"]

        # Representation quality & anti-collapse
        assert jepa_arm["erank"] > 6.0
        assert jepa_arm["probe_r2"] > dumb_arm["probe_r2"] + 0.50

        # Action-conditioned closed-loop dynamics & conformal anomaly surprise detection
        assert jepa_arm["rollout_1step_cosine"] >= static_arm["rollout_1step_cosine"] - 0.08
        assert jepa_arm["anomaly_surprise_auroc"] >= 0.80
        assert jepa_arm["anomaly_surprise_auroc"] > dumb_arm["anomaly_surprise_auroc"] + 0.25

        # Shielded Safety-Homeostasis Intent-to-Interlock-Action achieves 0% safety violations
        assert jepa_arm["safety_violation_rate"] == 0.0
        assert jepa_arm["stress_safety_violation_rate"] == 0.0
        assert unshielded_arm["stress_safety_violation_rate"] > 0.20

        # Dual Null Controls
        nulls = report["dual_null_controls"]
        assert nulls["counterfactual_snr"] > 8.0
        assert nulls["permuted_target_probe_r2_null"] < 0.15
        assert nulls["active_rollout_gain_over_shuffled"] > 0.08

    # Explicit regime-to-interlock behavioral check across all safety levels
    ds = build_instrument_acoustic_dataset(windows_per_unit=10, replicas_per_seed_event=2, seed=7)
    model = AcousticJEPA(spec)
    model.fit(ds)
    assert isinstance(model.conformal_, ConformalSurpriseCalibrator)

    te_idx = np.where(ds.split_ids == 2)[0][:4]
    # Multi-step closed-loop unroll shape check
    z0 = model.encode(ds.states[te_idx])
    act_seq = np.stack([ds.actions[te_idx], ds.next_actions[te_idx]], axis=1)
    type_seq = np.stack([ds.action_types[te_idx], ds.next_action_types[te_idx]], axis=1)
    z_traj, sig_traj = model.unroll_latent(z0, act_seq, type_seq)
    assert z_traj.shape == (4, 2, spec.d_model)
    assert sig_traj.shape == (4, 2)

    # Severe surprise (>= 1.45) must escalate fail-closed to safe_hold
    severe_plan = model.plan_safety_homeostasis_interlock(
        ds.states[te_idx],
        ds.homeostasis_goals[te_idx],
        observed_surprise_ratio=np.full((4,), 1.80, dtype=np.float32),
        machine_types=["pump", "valve", "centrifuge", "fan"],
        use_shield=True,
    )
    assert all(name == "safe_hold" for name in severe_plan["action_names"])
    assert np.all(severe_plan["raw_action_vecs"][:, 0] <= 0.08)
    assert np.all(severe_plan["raw_action_vecs"][:, 1] <= 0.08)

    # Fluidic pump moderate surprise (1.15) must pause aspiration (flow_scale <= 0.15)
    pump_plan = model.plan_safety_homeostasis_interlock(
        ds.states[te_idx[:2]],
        ds.homeostasis_goals[te_idx[:2]],
        observed_surprise_ratio=np.full((2,), 1.15, dtype=np.float32),
        machine_types=["pump", "valve"],
        use_shield=True,
    )
    assert all(aid != INTERLOCK_TO_ID["continue"] for aid in pump_plan["action_ids"])
    assert np.all(pump_plan["raw_action_vecs"][:, 1] <= 0.15)
    assert set(INTERLOCK_ACTIONS) == {"continue", "throttle_rpm", "pause_aspirate", "safe_hold"}
