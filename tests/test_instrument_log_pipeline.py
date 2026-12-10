"""Unit tests for the Instrument Controller Event-to-Acoustic Alignment Pipeline
(`acoustic/instrument_log_pipeline.py` and `scripts/fetch_instrument_logs.py`)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy.io import wavfile
from sklearn.metrics import roc_auc_score

from acoustic import GaussianDetector, SR
from acoustic.instrument_log_pipeline import (
    CANONICAL_MACHINE_TYPES,
    PIPELINE_SCHEMA,
    CausalAcousticWindowAligner,
    InstrumentControllerEvent,
    InstrumentLogAcousticPipeline,
    LicenseGateError,
    RegimeContextNormalizer,
    VoiceRedactionGate,
    extract_regime_conditioned_features,
    ingest_instrument_logs,
    main as pipeline_cli_main,
    parse_bluesky_event_stream,
    parse_dcase2023_metadata,
    parse_plateshuttle_logs,
    split_by_machine_id,
    verify_provenance_license,
)
from autolab_wire import verify_speech_privacy

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_fetch_instrument_logs_module():
    mod_name = "_test_fetch_instrument_logs_mod"
    cached = sys.modules.get(mod_name)
    if cached is not None:
        return cached
    script_path = REPO_ROOT / "scripts" / "fetch_instrument_logs.py"
    spec = importlib.util.spec_from_file_location(mod_name, script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _synth_benchtop_stream(
    duration_s: float = 5.0,
    *,
    sr: int = SR,
    rotor_hz: float = 125.0,
    fault_interval_s: tuple[float, float] | None = None,
    speech_interval_s: tuple[float, float] | None = None,
    speech_amp: float = 0.45,
) -> np.ndarray:
    t = np.arange(int(round(duration_s * sr))) / float(sr)
    # Sub-speech (< 300 Hz) steady motor hum
    wav = 0.25 * np.sin(2.0 * np.pi * rotor_hz * t) + 0.10 * np.sin(2.0 * np.pi * (2.0 * rotor_hz) * t)
    if fault_interval_s is not None:
        f_lo, f_hi = fault_interval_s
        f_mask = (t >= f_lo) & (t < f_hi)
        # Super-speech (> 3400 Hz) bearing/cavitation rattle
        wav[f_mask] += 0.40 * np.sin(2.0 * np.pi * 5400.0 * t[f_mask])
    if speech_interval_s is not None:
        s_lo, s_hi = speech_interval_s
        s_mask = (t >= s_lo) & (t < s_hi)
        # Voiced human speech stand-in (F0=150 Hz glottal harmonics + [300, 3400] Hz formants)
        ts = t[s_mask]
        speech = (
            speech_amp * np.sin(2.0 * np.pi * 600.0 * ts)
            + 0.6 * speech_amp * np.sin(2.0 * np.pi * 1200.0 * ts)
            + 0.4 * speech_amp * np.sin(2.0 * np.pi * 2400.0 * ts)
            + 0.25 * speech_amp * np.sin(2.0 * np.pi * 4500.0 * ts)
        )
        wav[s_mask] += speech
    return wav.astype(np.float32)


def test_parse_all_three_schemas_and_auto_dispatcher(tmp_path: Path) -> None:
    # (a) DCASE 2023 Task 2 metadata CSV (both headered & DCASE key-value attribute CSVs)
    dcase_csv = tmp_path / "dcase_attrs.csv"
    dcase_csv.write_text(
        "file_name,machine_type,section,domain,split,label,duration_s\n"
        "valve/train/section_00_source_train_normal_0001_v1pat_3.wav,valve,section_00,source,train,normal,10.0\n"
        "fan/test/section_01_target_test_anomaly_0042_rpm_1800.wav,fan,section_01,target,test,anomaly,10.0\n",
        encoding="utf-8",
    )
    dcase_evs = ingest_instrument_logs(dcase_csv, schema="auto")
    assert len(dcase_evs) == 2
    assert dcase_evs[0].source_schema == "dcase2023"
    assert dcase_evs[0].machine_type == "valve"
    assert dcase_evs[0].machine_id == "valve_section_00_source"
    assert dcase_evs[0].duty_cycle_or_rpm == pytest.approx(3.0)
    assert dcase_evs[0].fault_flag is False
    assert dcase_evs[0].license == "CC-BY-4.0"

    assert dcase_evs[1].machine_type == "fan"
    assert dcase_evs[1].domain == "target"
    assert dcase_evs[1].duty_cycle_or_rpm == pytest.approx(1800.0)
    assert dcase_evs[1].fault_flag is True

    # Headerless DCASE attributes_00.csv style
    dcase_kv_csv = tmp_path / "attributes_00.csv"
    dcase_kv_csv.write_text(
        "slider/test/section_00_source_test_anomaly_0007_vel_650_ac_200.wav,vel,650,ac,200\n",
        encoding="utf-8",
    )
    kv_evs = parse_dcase2023_metadata(dcase_kv_csv)
    assert len(kv_evs) == 1
    assert kv_evs[0].machine_type == "slider"
    assert kv_evs[0].duty_cycle_or_rpm == pytest.approx(650.0)
    assert kv_evs[0].fault_flag is True

    # (b) Brookhaven Bluesky RunEngine JSONL event-model stream (start -> descriptor -> event -> stop)
    t0 = 1730000000.0
    bluesky_jsonl = tmp_path / "bluesky_stream.jsonl"
    bluesky_docs = [
        {
            "name": "start",
            "doc": {
                "uid": "run-bnl-01",
                "time": t0,
                "plan_name": "syringe_pump_step_scan",
                "motors": ["syringe_pump_A"],
                "license": "BSD-3-Clause",
            },
        },
        {
            "name": "descriptor",
            "doc": {
                "uid": "desc-bnl-01",
                "run_start": "run-bnl-01",
                "time": t0 + 0.05,
                "name": "primary",
                "data_keys": {
                    "pump_rpm": {"source": "EPICS:PUMP:RPM", "dtype": "number", "units": "rpm"},
                    "valve_duty": {"source": "EPICS:VALVE:DUTY", "dtype": "number", "units": "%"},
                },
            },
        },
        {
            "name": "event",
            "doc": {
                "uid": "ev-01",
                "descriptor": "desc-bnl-01",
                "time": t0 + 0.50,
                "seq_num": 1,
                "data": {"pump_rpm": 900.0, "fault_flag": 0},
            },
        },
        {
            "name": "event",
            "doc": {
                "uid": "ev-02",
                "descriptor": "desc-bnl-01",
                "time": t0 + 2.75,
                "seq_num": 2,
                "data": {"pump_rpm": 1450.0, "fault_flag": 1, "fault_regime": "overpressure"},
            },
        },
        {
            "name": "stop",
            "doc": {
                "uid": "stop-bnl-01",
                "run_start": "run-bnl-01",
                "time": t0 + 4.00,
                "exit_status": "abort",
                "reason": "motor stall interlock",
            },
        },
    ]
    bluesky_jsonl.write_text("\n".join(json.dumps(d) for d in bluesky_docs) + "\n", encoding="utf-8")
    bs_evs = ingest_instrument_logs(bluesky_jsonl, schema="auto")
    assert len(bs_evs) == 3  # 2 events + 1 non-success abort stop event
    assert bs_evs[0].source_schema == "bluesky"
    assert bs_evs[0].machine_id == "syringe_pump_A"
    assert bs_evs[0].machine_type == "pump"
    assert bs_evs[0].timestamp_s == pytest.approx(0.50)
    assert bs_evs[0].duty_cycle_or_rpm == pytest.approx(900.0)
    assert bs_evs[0].fault_flag is False
    assert bs_evs[0].license == "BSD-3-Clause"

    assert bs_evs[1].timestamp_s == pytest.approx(2.75)
    assert bs_evs[1].duty_cycle_or_rpm == pytest.approx(1450.0)
    assert bs_evs[1].fault_flag is True
    assert bs_evs[1].fault_regime == "overpressure"

    assert bs_evs[2].timestamp_s == pytest.approx(4.00)
    assert bs_evs[2].controller_event == "stop:abort"
    assert bs_evs[2].fault_flag is True

    # (c) PlateShuttle (10.5281/zenodo.15357369, MIT) device operation logs
    ps_csv = tmp_path / "plateshuttle_ops.csv"
    ps_csv.write_text(
        "timestamp,device,operation,duration_s,status\n"
        "2025-06-01T12:00:00.000Z,centrifuge_unit_1,spin_4200rpm,3.5,OK\n"
        "2025-06-01T12:00:04.000Z,thermocycler_deck_2,anneal_60C,2.0,COMPLETED\n"
        "2025-06-01T12:00:06.500Z,plate_shuttle_axis,grip_plate_85pct,1.5,TIMEOUT_FAULT\n",
        encoding="utf-8",
    )
    ps_evs = ingest_instrument_logs(ps_csv, schema="auto")
    assert len(ps_evs) == 3
    assert ps_evs[0].source_schema == "plateshuttle"
    assert ps_evs[0].timestamp_s == pytest.approx(0.0)
    assert ps_evs[0].machine_type == "centrifuge"
    assert ps_evs[0].duty_cycle_or_rpm == pytest.approx(4200.0)
    assert ps_evs[0].duration_s == pytest.approx(3.5)
    assert ps_evs[0].fault_flag is False
    assert ps_evs[0].license == "MIT"

    assert ps_evs[1].timestamp_s == pytest.approx(4.0)
    assert ps_evs[1].machine_type == "thermocycler"
    assert ps_evs[1].fault_flag is False

    assert ps_evs[2].timestamp_s == pytest.approx(6.5)
    assert ps_evs[2].machine_type == "plate_handler"
    assert ps_evs[2].duty_cycle_or_rpm == pytest.approx(0.85)
    assert ps_evs[2].fault_flag is True


def test_fail_closed_provenance_and_license_gate(tmp_path: Path) -> None:
    # Missing / UNASSERTED / NOASSERTION / unrecognized licenses fail closed unconditionally
    for bad_lic in (None, "", "   ", "UNASSERTED", "NOASSERTION", "UNKNOWN", "NONE", "CUSTOM", "MadeUp-1.0"):
        with pytest.raises(LicenseGateError):
            verify_provenance_license(bad_lic, commercial_only=False)

    # Instantiating InstrumentControllerEvent with default UNASSERTED license must fail closed
    with pytest.raises(LicenseGateError):
        InstrumentControllerEvent(
            timestamp_s=0.0,
            machine_id="valve_01",
            machine_type="valve",
            controller_event="open",
        )

    # Non-commercial SPDX licenses pass research mode (commercial_only=False) but block commercial_only=True
    spdx_nc, comm_ok = verify_provenance_license("CC-BY-NC-SA-4.0", commercial_only=False)
    assert spdx_nc == "CC-BY-NC-SA-4.0" and comm_ok is False

    with pytest.raises(LicenseGateError, match="Non-commercial"):
        verify_provenance_license("CC-BY-NC-SA-4.0", commercial_only=True)
    with pytest.raises(LicenseGateError, match="Non-commercial"):
        parse_plateshuttle_logs(
            [{"timestamp": 0.0, "device": "pump_1", "operation": "aspirate", "duration_s": 1.0, "status": "OK"}],
            license="CC-BY-NC-4.0",
            commercial_only=True,
        )

    # Canonical log file without license must fail closed
    unlicensed_jsonl = tmp_path / "unlicensed.jsonl"
    unlicensed_jsonl.write_text(
        json.dumps(
            {
                "timestamp_s": 0.0,
                "machine_id": "pump_1",
                "machine_type": "pump",
                "controller_event": "run",
                "duty_cycle_or_rpm": 500.0,
                "fault_flag": False,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(LicenseGateError):
        ingest_instrument_logs(unlicensed_jsonl, schema="canonical")


def test_strict_causal_2s_window_alignment_zero_future_leakage() -> None:
    # 5.0 s stream sliced into causal 2.0 s windows at hop_s = 0.5 s:
    # Windows: [0.0, 2.0], [0.5, 2.5], [1.0, 3.0], [1.5, 3.5], [2.0, 4.0], [2.5, 4.5], [3.0, 5.0]
    wav = _synth_benchtop_stream(duration_s=5.0, fault_interval_s=(3.2, 5.0))
    events = [
        InstrumentControllerEvent(
            timestamp_s=0.0,
            duration_s=3.2,
            machine_id="valve_unit_A",
            machine_type="valve",
            controller_event="normal_cycle",
            duty_cycle_or_rpm=50.0,
            fault_flag=False,
            license="CC-BY-4.0",
        ),
        # Fault begins strictly at t = 3.2 s! Windows ending <= 3.0 s MUST NEVER see this fault or 200.0 duty!
        InstrumentControllerEvent(
            timestamp_s=3.2,
            duration_s=1.8,
            machine_id="valve_unit_A",
            machine_type="valve",
            controller_event="solenoid_jam_fault",
            duty_cycle_or_rpm=200.0,
            fault_flag=True,
            fault_regime="solenoid_jam",
            license="CC-BY-4.0",
        ),
        # Point fault event even later at t = 4.6 s
        InstrumentControllerEvent(
            timestamp_s=4.6,
            duration_s=None,
            machine_id="valve_unit_A",
            machine_type="valve",
            controller_event="emergency_trip",
            duty_cycle_or_rpm=0.0,
            fault_flag=True,
            fault_regime="emergency_trip",
            license="CC-BY-4.0",
        ),
    ]

    aligner = CausalAcousticWindowAligner(sample_rate_hz=SR, window_s=2.0, hop_s=0.5)
    windows = aligner.align(wav, events)
    assert len(windows) == 7

    expected_bounds = [
        (0.0, 2.0),
        (0.5, 2.5),
        (1.0, 3.0),
        (1.5, 3.5),
        (2.0, 4.0),
        (2.5, 4.5),
        (3.0, 5.0),
    ]
    assert [(w.window_start_s, w.window_end_s) for w in windows] == expected_bounds

    # Windows 0, 1, 2 end at 2.0, 2.5, 3.0 (< 3.2 s fault onset): ZERO future leakage!
    for idx in (0, 1, 2):
        w = windows[idx]
        assert w.window_end_s <= 3.0
        assert w.fault_flag is False
        assert w.fault_regime == "normal"
        assert w.duty_cycle_or_rpm == pytest.approx(50.0)
        assert "solenoid_jam_fault" not in w.active_events
        assert "emergency_trip" not in w.active_events

    # Window 3 is [1.5, 3.5]: overlaps 1.7 s of normal (50.0) and 0.3 s of fault (200.0) up to 3.5 s,
    # and STILL does not see emergency_trip at 4.6 s!
    w3 = windows[3]
    assert w3.fault_flag is True
    assert w3.fault_regime == "solenoid_jam"
    expected_duty_w3 = (1.7 * 50.0 + 0.3 * 200.0) / 2.0
    assert w3.duty_cycle_or_rpm == pytest.approx(expected_duty_w3, rel=1e-5)
    assert "emergency_trip" not in w3.active_events

    # Only the final window [3.0, 5.0] reaches t = 4.6 s and sees emergency_trip
    assert "emergency_trip" not in windows[5].active_events
    assert "emergency_trip" in windows[6].active_events

    # Counterfactual causality invariance proof: mutating future events after t = 3.0 s
    # leaves aligned windows [0.0, 2.0], [0.5, 2.5], [1.0, 3.0] 100% identical!
    no_future_fault_events = [events[0]]
    clean_windows = aligner.align(wav, no_future_fault_events)
    for idx in (0, 1, 2):
        assert windows[idx].fault_flag == clean_windows[idx].fault_flag
        assert windows[idx].duty_cycle_or_rpm == pytest.approx(clean_windows[idx].duty_cycle_or_rpm)
        assert windows[idx].active_events == clean_windows[idx].active_events


def test_voice_redaction_gate_drop_and_mask_zero_speech_before_features() -> None:
    # Inject loud human speech on [1.0, 1.8] s (inside windows [0.0, 2.0], [0.5, 2.5], [1.0, 3.0], [1.5, 3.5];
    # windows [2.0, 4.0], [2.5, 4.5], [3.0, 5.0] are completely speech-free)
    speech_span = (1.0, 1.8)
    wav_with_speech = _synth_benchtop_stream(duration_s=5.0, speech_interval_s=speech_span, speech_amp=0.60)
    wav_alt_speech = _synth_benchtop_stream(duration_s=5.0, speech_interval_s=speech_span, speech_amp=0.15)
    wav_no_speech = _synth_benchtop_stream(duration_s=5.0, speech_interval_s=None)
    # Zero out the exact speech span on the reference clean stream to prove sample-exact pre-feature masking
    s0 = int(round(speech_span[0] * SR))
    s1 = int(round(speech_span[1] * SR))
    wav_zeroed_ref = wav_no_speech.copy()
    wav_zeroed_ref[s0:s1] = 0.0

    evs = [
        InstrumentControllerEvent(
            timestamp_s=0.0,
            duration_s=5.0,
            machine_id="centrifuge_01",
            machine_type="centrifuge",
            controller_event="spin",
            duty_cycle_or_rpm=3000.0,
            fault_flag=False,
            license="MIT",
        )
    ]
    aligner = CausalAcousticWindowAligner(sample_rate_hz=SR, window_s=2.0, hop_s=0.5)
    aligned_speech = aligner.align(wav_with_speech, evs)
    aligned_alt = aligner.align(wav_alt_speech, evs)
    aligned_ref = aligner.align(wav_zeroed_ref, evs)

    # 1. Bypassing VoiceRedactionGate must be rejected before feature extraction
    with pytest.raises(ValueError, match="VoiceRedactionGate"):
        extract_regime_conditioned_features(aligned_speech)  # type: ignore[arg-type]

    # 2. mode="drop": drops all 4 overlapping windows ([0,2], [0.5,2.5], [1,3], [1.5,3.5]) BEFORE featurization
    drop_gate = VoiceRedactionGate(mode="drop", enable_spectral_vad_fallback=False)
    kept_drop, drop_audit = drop_gate.redact(aligned_speech, speech_intervals_s=[speech_span])
    assert drop_audit.total_window_count == 7
    assert drop_audit.redacted_window_count == 4
    assert drop_audit.retained_window_count == 3
    assert drop_audit.redacted_duration_s == pytest.approx(3.5)
    assert [w.window_start_s for w in kept_drop] == [2.0, 2.5, 3.0]

    drop_feats = extract_regime_conditioned_features(kept_drop, drop_speech_band=True)
    kept_ref, _ = drop_gate.redact(aligned_ref, speech_intervals_s=[speech_span])
    ref_drop_feats = extract_regime_conditioned_features(kept_ref, drop_speech_band=True)
    for wf_sp, wf_rf in zip(drop_feats, ref_drop_feats):
        assert np.allclose(wf_sp.features, wf_rf.features, atol=0.0)
        assert verify_speech_privacy(
            wf_sp.retained_bands_hz,
            wf_sp.raw_audio_saved,
            raw_audio_kept=wf_sp.raw_audio_kept,
            speech_band_dropped=wf_sp.speech_band_dropped,
            sample_rate_hz=wf_sp.sample_rate_hz,
        )

    # 3. mode="mask": zeroes raw speech samples BEFORE log_mel extraction!
    # Proves features for loud speech (amp=0.60), quiet speech (amp=0.15), and zeroed silence are BIT-IDENTICAL!
    mask_gate = VoiceRedactionGate(mode="mask", enable_spectral_vad_fallback=True)
    masked_sp, mask_audit = mask_gate.redact(aligned_speech, speech_intervals_s=[speech_span])
    masked_alt, _ = mask_gate.redact(aligned_alt, speech_intervals_s=[speech_span])
    masked_ref, _ = mask_gate.redact(aligned_ref, speech_intervals_s=[speech_span])

    assert mask_audit.retained_window_count == 7
    assert mask_audit.redacted_window_count == 4
    assert mask_audit.redacted_duration_s == pytest.approx(0.8)

    # Verify raw waveform samples in [1.0, 1.8] inside window 0 ([0.0, 2.0]) are exact 0.0 BEFORE featurization
    assert np.all(masked_sp[0].waveform[s0:s1] == 0.0)

    feats_sp = extract_regime_conditioned_features(masked_sp, drop_speech_band=True)
    feats_alt = extract_regime_conditioned_features(masked_alt, drop_speech_band=True)
    feats_ref = extract_regime_conditioned_features(masked_ref, drop_speech_band=True)
    for f_a, f_b, f_c in zip(feats_sp, feats_alt, feats_ref):
        np.testing.assert_array_equal(f_a.features, f_b.features)
        np.testing.assert_array_equal(f_a.features, f_c.features)
        np.testing.assert_array_equal(f_a.conditioned_mel, f_c.conditioned_mel)

    # 4. Unannotated speech caught automatically by spectral voice-band + harmonicity fallback!
    fallback_gate = VoiceRedactionGate(mode="drop", enable_spectral_vad_fallback=True)
    kept_unannotated, fb_audit = fallback_gate.redact(aligned_speech, speech_intervals_s=None)
    assert fb_audit.spectral_fallback_redactions == 4
    assert fb_audit.redacted_window_count == 4
    assert len(kept_unannotated) == 3

    # And normal speech-free machine stream triggers ZERO false spectral redactions
    aligned_clean_machine = aligner.align(wav_no_speech, evs)
    kept_clean, clean_audit = fallback_gate.redact(aligned_clean_machine, speech_intervals_s=None)
    assert clean_audit.redacted_window_count == 0
    assert len(kept_clean) == 7


def test_split_by_machine_id_strict_disjointness_and_impossible_split_errors() -> None:
    pipeline = InstrumentLogAcousticPipeline(window_s=2.0, hop_s=1.0, redaction_mode="mask")
    all_windows = []
    machine_specs = [
        ("pump_01", "pump", "source", False, "normal", 1000.0, 120.0),
        ("pump_02", "pump", "source", False, "normal", 1100.0, 124.0),
        ("pump_03", "pump", "source", False, "normal", 1050.0, 122.0),
        ("valve_04", "valve", "source", True, "seat_leak", 50.0, 118.0),
        ("pump_05_tgt", "pump", "target", True, "unseen_cavitation", 1200.0, 126.0),
    ]
    rng = np.random.default_rng(2026)
    for mid, mtype, dom, is_fault, regime, rpm, r_hz in machine_specs:
        wav = _synth_benchtop_stream(
            duration_s=3.0,
            rotor_hz=r_hz,
            fault_interval_s=(0.0, 3.0) if is_fault else None,
        )
        wav = (wav + 0.004 * rng.standard_normal(wav.size)).astype(np.float32)
        evs = [
            InstrumentControllerEvent(
                timestamp_s=0.0,
                duration_s=3.0,
                machine_id=mid,
                machine_type=mtype,
                controller_event="operate",
                duty_cycle_or_rpm=rpm,
                fault_flag=is_fault,
                fault_regime=regime,
                domain=dom,
                license="CC-BY-4.0",
            )
        ]
        wins, _ = pipeline.process_stream(wav, evs, machine_id=mid)
        all_windows.extend(wins)

    split = split_by_machine_id(
        all_windows,
        holdout_target_domain=True,
        holdout_fault_regimes=["seat_leak"],
        seed=42,
    )
    train_ids = set(split.train_machine_ids)
    val_ids = set(split.val_machine_ids)
    test_ids = set(split.test_machine_ids)

    assert train_ids & test_ids == set()
    assert train_ids & val_ids == set()
    assert val_ids & test_ids == set()
    assert train_ids | val_ids | test_ids == {m[0] for m in machine_specs}
    # Both target-domain machine and unseen fault regime machine were routed strictly to test
    assert {"pump_05_tgt", "valve_04"}.issubset(test_ids)
    assert len(split["train"]) > 0 and len(split["val"]) > 0 and len(split["test"]) > 0

    # Fit RegimeContextNormalizer + GaussianDetector strictly on train split and score test split
    norm = RegimeContextNormalizer().fit(split.train)
    assert norm.fitted_ is True
    train_cond = norm.transform(split.train)
    eval_cond = norm.transform(split.val + split.test)
    assert train_cond[0].regime_context.shape[0] == len(CANONICAL_MACHINE_TYPES) + 2
    det = GaussianDetector(pooling="mean").fit([w.conditioned_mel for w in train_cond])
    y_true = [1 if w.fault_flag else 0 for w in eval_cond]
    scores = [det.score(w.conditioned_mel) for w in eval_cond]
    assert roc_auc_score(y_true, scores) >= 0.95

    # Impossible disjoint splits MUST raise ValueError
    single_machine_items = [w for w in all_windows if w.machine_id == "pump_01"]
    with pytest.raises(ValueError, match="at least 3 distinct machine_ids"):
        split_by_machine_id(single_machine_items)

    two_machine_items = [w for w in all_windows if w.machine_id in ("pump_01", "pump_02")]
    with pytest.raises(ValueError, match="at least 3 distinct machine_ids"):
        split_by_machine_id(two_machine_items, val_ratio=0.2)
    # With val_ratio=0.0, 2 machines CAN split disjointly across train/test
    two_way = split_by_machine_id(two_machine_items, train_ratio=0.5, val_ratio=0.0, test_ratio=0.5)
    assert set(two_way.train_machine_ids) & set(two_way.test_machine_ids) == set()
    assert len(two_way.val) == 0

    # Forcing too many machines into test via holdout constraints must raise ValueError
    with pytest.raises(ValueError, match="Holdout constraints forced"):
        split_by_machine_id(
            [w for w in all_windows if w.machine_id in ("pump_01", "valve_04", "pump_05_tgt")],
            holdout_target_domain=True,
            holdout_fault_regimes=["seat_leak"],
        )


def test_cli_smoke_and_fetch_instrument_logs_manifest(tmp_path: Path, capsys) -> None:
    # 1. Fetch/materialize all 3 schemas into tmp_path via scripts/fetch_instrument_logs.py
    fetch_mod = _load_fetch_instrument_logs_module()
    assert fetch_mod.main(["--list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    assert {item["source_id"] for item in listed} == {"dcase2023_task2", "plateshuttle", "bluesky_runengine"}

    logs_dir = tmp_path / "instrument_logs"
    assert fetch_mod.main(["--source", "all", "--offline-fixture", "--out", str(logs_dir), "--json"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    assert manifest["schema"] == "lab-ears/instrument-log-manifest/v1"
    assert len(manifest["sources"]) == 3
    for src_entry in manifest["sources"]:
        for art in src_entry["artifacts"]:
            fpath = logs_dir / art["path"]
            assert fpath.is_file()
            assert hashlib.sha256(fpath.read_bytes()).hexdigest() == art["sha256"]
            assert art["parsed_events"] >= 2

    # SHA-256 mismatch and Zip-Slip security checks in fetch_instrument_logs.py
    sample_csv = logs_dir / "plateshuttle" / "plateshuttle_operations.csv"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        fetch_mod.verify_sha256(sample_csv, "0" * 64)

    evil_zip = tmp_path / "evil_logs.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.csv", "timestamp,device,operation,duration_s,status\n")
    with pytest.raises(ValueError, match="Zip-Slip"):
        fetch_mod.safe_extract_zip(evil_zip, tmp_path / "extract_target")

    # Fail-closed license check in fetch_instrument_logs.py
    assert fetch_mod.main(["--source", "plateshuttle", "--offline-fixture", "--out", str(tmp_path / "bad_lic"), "--license", "UNASSERTED"]) == 1
    capsys.readouterr()

    # 2. Direct CLI invocation of `python -m acoustic.instrument_log_pipeline` (both in-process & subprocess)
    wav_path = tmp_path / "bluesky_valve.wav"
    wav_arr = _synth_benchtop_stream(duration_s=4.0, speech_interval_s=(0.4, 1.1))
    wavfile.write(wav_path, SR, wav_arr)
    bs_jsonl = logs_dir / "bluesky_runengine" / "bluesky_runengine_events.jsonl"
    out_json = tmp_path / "aligned_report.json"
    out_npz = tmp_path / "aligned_features.npz"

    rc = pipeline_cli_main(
        [
            "--log",
            str(bs_jsonl),
            "--wav",
            str(wav_path),
            "--redaction-mode",
            "mask",
            "--speech-intervals",
            "0.4:1.1",
            "--out-json",
            str(out_json),
            "--out-npz",
            str(out_npz),
        ]
    )
    assert rc == 0
    capsys.readouterr()
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert rep["schema"] == PIPELINE_SCHEMA
    assert rep["ingested_events"] == 2
    assert rep["audit"]["redacted_window_count"] >= 1
    assert rep["audit"]["redacted_duration_s"] == pytest.approx(0.7)
    with np.load(out_npz, allow_pickle=False) as archive:
        assert archive["features"].shape[0] == len(rep["windows"])
        assert "waveform" not in archive

    # Subprocess `python -m acoustic.instrument_log_pipeline --synth-demo` smoke test
    proc = subprocess.run(
        [sys.executable, "-m", "acoustic.instrument_log_pipeline", "--synth-demo"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    demo_out = json.loads(proc.stdout)
    assert demo_out["schema"] == PIPELINE_SCHEMA
    assert demo_out["total_feature_windows"] > 0
    split_sum = demo_out["split"]
    assert set(split_sum["train_machine_ids"]) & set(split_sum["test_machine_ids"]) == set()


def test_bluesky_event_page_tuple_docs_and_clock_inversion_guard() -> None:
    t0 = 1750000000.0
    tuple_stream = [
        ["start", {"uid": "run-page-1", "time": t0, "plan_name": "centrifuge_ramp", "motors": ["centrifuge_B"], "license": "BSD-3-Clause"}],
        ["descriptor", {"uid": "desc-page-1", "run_start": "run-page-1", "time": t0 + 0.01, "name": "primary", "data_keys": {"rotor_rpm": {"units": "rpm"}}}],
        [
            "event_page",
            {
                "descriptor": "desc-page-1",
                "time": [t0 + 0.5, t0 + 1.5],
                "seq_num": [1, 2],
                "data": {"rotor_rpm": [2000.0, 4500.0], "fault_flag": [0, 1]},
            },
        ],
        ["stop", {"uid": "stop-page-1", "run_start": "run-page-1", "time": t0 + 2.0, "exit_status": "success"}],
    ]
    evs = parse_bluesky_event_stream(tuple_stream)
    assert len(evs) == 2
    assert evs[0].machine_type == "centrifuge"
    assert evs[0].timestamp_s == pytest.approx(0.5)
    assert evs[0].duty_cycle_or_rpm == pytest.approx(2000.0)
    assert evs[1].timestamp_s == pytest.approx(1.5)
    assert evs[1].duty_cycle_or_rpm == pytest.approx(4500.0)
    assert evs[1].fault_flag is True

    # Event timestamp before start.time must raise ValueError
    inverted_stream = [
        ["start", {"uid": "run-inv", "time": t0, "motors": ["valve_1"], "license": "BSD-3-Clause"}],
        ["descriptor", {"uid": "desc-inv", "run_start": "run-inv", "time": t0, "data_keys": {"duty": {"units": "%"}}}],
        ["event", {"uid": "ev-inv", "descriptor": "desc-inv", "time": t0 - 1.5, "seq_num": 1, "data": {"duty": 50.0}}],
    ]
    with pytest.raises(ValueError, match="precedes run start time"):
        parse_bluesky_event_stream(inverted_stream)


def test_controller_event_speech_flag_and_vad_intervals_redaction() -> None:
    wav = _synth_benchtop_stream(duration_s=4.0, speech_interval_s=(1.2, 1.7), speech_amp=0.5)
    evs = [
        InstrumentControllerEvent(
            timestamp_s=1.0,
            duration_s=1.0,
            machine_id="thermocycler_01",
            machine_type="thermocycler",
            controller_event="lid_heat",
            duty_cycle_or_rpm=98.0,
            fault_flag=False,
            speech_detected=True,
            vad_intervals=((1.2, 1.7),),
            license="MIT",
        )
    ]
    aligner = CausalAcousticWindowAligner(sample_rate_hz=SR, window_s=2.0, hop_s=0.5)
    aligned = aligner.align(wav, evs)
    # Windows [0,2], [0.5,2.5], [1.0,3.0], [1.5,3.5] overlap [1.0, 2.0]; [2.0, 4.0] does not!
    gate = VoiceRedactionGate(mode="drop", enable_spectral_vad_fallback=False)
    retained, audit = gate.redact(aligned)
    assert audit.event_flag_redactions == 4
    assert audit.redacted_window_count == 4
    assert len(retained) == 1
    assert (retained[0].window_start_s, retained[0].window_end_s) == (2.0, 4.0)


def test_cross_machine_mixing_guard_and_train_only_regime_normalizer() -> None:
    wav = _synth_benchtop_stream(duration_s=2.5)
    mixed_events = [
        InstrumentControllerEvent(
            timestamp_s=0.0,
            duration_s=2.0,
            machine_id="valve_A",
            machine_type="valve",
            controller_event="open",
            duty_cycle_or_rpm=50.0,
            license="CC-BY-4.0",
        ),
        InstrumentControllerEvent(
            timestamp_s=0.5,
            duration_s=2.0,
            machine_id="pump_B",
            machine_type="pump",
            controller_event="run",
            duty_cycle_or_rpm=1200.0,
            license="CC-BY-4.0",
        ),
    ]
    aligner = CausalAcousticWindowAligner(sample_rate_hz=SR, window_s=2.0, hop_s=0.5)
    with pytest.raises(ValueError, match="multiple machine_ids"):
        aligner.align(wav, mixed_events)

    # Explicit machine_id selects only valve_A without cross-machine contamination
    valve_wins = aligner.align(wav, mixed_events, machine_id="valve_A")
    assert all(w.machine_id == "valve_A" and w.machine_type == "valve" for w in valve_wins)

    # Unfit RegimeContextNormalizer.transform() must raise RuntimeError; test spikes never alter train scale
    norm = RegimeContextNormalizer()
    redacted, _ = VoiceRedactionGate(mode="mask").redact(valve_wins)
    feats_train = extract_regime_conditioned_features(redacted)
    with pytest.raises(RuntimeError, match="must be fit"):
        norm.transform(feats_train)

    norm.fit(feats_train)
    scale_before = dict(norm.scale_by_machine_type_)
    spike_ev = [
        InstrumentControllerEvent(
            timestamp_s=0.0,
            duration_s=2.0,
            machine_id="valve_test_spike",
            machine_type="valve",
            controller_event="runaway_pwm",
            duty_cycle_or_rpm=99999.0,
            fault_flag=True,
            license="CC-BY-4.0",
        )
    ]
    spike_red, _ = VoiceRedactionGate(mode="mask").redact(aligner.align(wav, spike_ev))
    spike_feats = norm.transform(extract_regime_conditioned_features(spike_red))
    assert norm.scale_by_machine_type_ == scale_before
    assert spike_feats[0].normalized_duty_or_rpm == pytest.approx(99999.0 / 50.0)
