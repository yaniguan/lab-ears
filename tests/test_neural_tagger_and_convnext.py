"""Offline unit tests for `TransformerBioesCrfTagger` and `MultiResSpectralConvNeXtDetector`.

Covers:
1. Constrained 17-state BIOES Linear-Chain CRF `forward_log_partition` and exact Viterbi invariants
   (brute-force partition parity, hard illegal-transition rejection, non-negative NLL, and mask
   padding invariance).
2. Character-offset fidelity, Unicode/punctuation span reconstruction, `parse_quantities()` unit
   normalization, and zero-leakage split guards on `TransformerBioesCrfTagger`.
3. Multi-resolution `(512, 1024, 2048)` STFT + spectral flux filterbank Hann-skirt bounds and
   speech-band (`300-3400 Hz`) zeroing invariance on `multi_res_featurize` and
   `MultiResSpectralConvNeXtDetector`.
4. Window-matched `2.0 s` `oof_chunk_conformal` streaming calibration, `allow_pickle=False` bundle
   persistence, and `monitor_stream()` `window_s` mismatch rejection.
5. Offline `--smoke` execution of `scripts/train_wlp_gpu.py` and `scripts/train_dcase_gpu.py`.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from acoustic.detect import (
    calibrate_streaming_with_mode,
    load_detector_bundle,
    save_detector_bundle,
)
from acoustic.features import SPEECH_BAND_HZ, SR, slice_wav_chunks
from acoustic.monitor import monitor_stream
from acoustic.spectral_convnext import (
    FULLBAND_FEAT_DIM,
    MULTIRES_N_FFTS,
    PRIVACY_FEAT_DIM,
    _build_branch_filterbank,
    multi_res_featurize,
)
from protocol.learned_tagger import CORE_LABELS
from protocol.neural_tagger import (
    TINY_OFFLINE_ENCODER,
    build_bioes_transition_masks,
    forward_log_partition_reference,
    verify_legal_bioes_path,
    viterbi_decode_reference,
)


def _write_brat_pair(folder: Path, stem: str, text: str, spans: list[tuple[str, str]]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{stem}.txt").write_text(text, encoding="utf-8")
    lines: list[str] = []
    cursor = 0
    for idx, (lbl, surface) in enumerate(spans, start=1):
        s = text.index(surface, cursor)
        e = s + len(surface)
        cursor = e
        lines.append(f"T{idx}\t{lbl} {s} {e}\t{surface}")
    (folder / f"{stem}.ann").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _synth_machine_clip(rng: np.random.Generator, *, anomaly: bool = False, seconds: float = 2.0) -> np.ndarray:
    t = np.arange(int(SR * seconds)) / float(SR)
    # Normal sub-230 Hz rotor fundamental + 2nd harmonic + gentle high-band hiss
    f0 = 105.0 * (1.0 + 0.008 * rng.standard_normal())
    x = 0.40 * np.sin(2.0 * np.pi * f0 * t) + 0.15 * np.sin(4.0 * np.pi * f0 * t)
    x = x + 0.015 * rng.standard_normal(len(t))
    if anomaly:
        # Impulsive > 4.5 kHz valve/bearing click bursts + narrowband 205 Hz blade-pass shift
        x = x + 0.30 * np.sin(2.0 * np.pi * 205.0 * t)
        for click_s in np.arange(0.25, seconds - 0.1, 0.45):
            i0 = int(click_s * SR)
            n_c = min(220, len(t) - i0)
            if n_c > 0:
                burst_t = np.arange(n_c) / float(SR)
                x[i0 : i0 + n_c] += 0.65 * np.sin(2.0 * np.pi * 5400.0 * burst_t) * np.exp(-np.arange(n_c) / 36.0)
    return x.astype(np.float32)


def _inband_speech_distractor(n_samples: int) -> np.ndarray:
    """Construct a multi-formant signal supported strictly inside `[330, 3320] Hz`."""
    t = np.arange(n_samples) / float(SR)
    # Integer cycles over clip duration guarantee exact discrete Fourier support inside [330, 3320] Hz
    dur = float(n_samples) / float(SR)
    freqs = [round(f * dur) / dur for f in (340.0, 620.0, 1180.0, 2350.0, 3280.0)]
    sig = sum(0.35 * np.sin(2.0 * np.pi * f * t + 0.3 * i) for i, f in enumerate(freqs))
    return np.asarray(sig, dtype=np.float32)


# --- 1. Reference BIOES 17-state CRF partition & Viterbi invariants (stdlib/NumPy) ---
def test_bioes_17state_space_and_bruteforce_partition_parity() -> None:
    states, s2i, legal_trans, legal_start, legal_end = build_bioes_transition_masks(CORE_LABELS)
    assert len(states) == 17
    assert states[0] == "O"
    assert sum(legal_start) == 1 + 2 * len(CORE_LABELS)  # O + 4 B-* + 4 S-* = 9
    assert sum(legal_end) == 1 + 2 * len(CORE_LABELS)  # O + 4 E-* + 4 S-* = 9

    # Brute-force check over all 17^3 = 4,913 length-3 sequences
    rng = np.random.default_rng(17)
    L = 3
    emissions = rng.normal(0.0, 1.2, size=(L, 17)).tolist()
    transitions = rng.normal(0.0, 0.8, size=(17, 17)).tolist()
    start_sc = rng.normal(0.0, 0.5, size=(17,)).tolist()
    end_sc = rng.normal(0.0, 0.5, size=(17,)).tolist()

    legal_scores: List[Tuple[float, Tuple[int, ...]]] = []
    for path in itertools.product(range(17), repeat=L):
        if not verify_legal_bioes_path(path, CORE_LABELS):
            continue
        sc = (
            start_sc[path[0]]
            + end_sc[path[-1]]
            + sum(emissions[t][path[t]] for t in range(L))
            + sum(transitions[path[t - 1]][path[t]] for t in range(1, L))
        )
        legal_scores.append((sc, path))

    assert len(legal_scores) > 0
    m = max(s for s, _ in legal_scores)
    brute_log_z = m + math.log(sum(math.exp(s - m) for s, _ in legal_scores))
    brute_best_sc, brute_best_path = max(legal_scores, key=lambda item: item[0])

    dp_log_z = forward_log_partition_reference(emissions, transitions, start_sc, end_sc, labels=CORE_LABELS)
    vit_path, vit_sc = viterbi_decode_reference(emissions, transitions, start_sc, end_sc, labels=CORE_LABELS)

    assert dp_log_z == pytest.approx(brute_log_z, abs=1e-6)
    assert vit_sc == pytest.approx(brute_best_sc, abs=1e-6)
    assert tuple(vit_path) == brute_best_path
    assert verify_legal_bioes_path(vit_path, CORE_LABELS)


def test_multires_filterbank_hann_skirt_and_speech_zeroing_numpy() -> None:
    # Verify every resolution's filterbank has strictly zero weight across [300 - skirt, 3400 + skirt] Hz
    for n_fft in MULTIRES_N_FFTS:
        skirt_hz = 2.0 * float(SR) / float(n_fft)
        fft_freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(SR))
        fb, valid_bins = _build_branch_filterbank(
            n_fft,
            sr=SR,
            drop_speech_band=True,
            narrowband_low=(n_fft == 2048),
        )
        forbidden = (fft_freqs > SPEECH_BAND_HZ[0] - skirt_hz) & (fft_freqs < SPEECH_BAND_HZ[1] + skirt_hz)
        assert not bool(valid_bins[forbidden].any())
        assert np.all(fb[:, forbidden] == 0.0)

    rng = np.random.default_rng(42)
    clean_clip = _synth_machine_clip(rng, anomaly=True, seconds=2.0)
    speech = _inband_speech_distractor(clean_clip.size)

    f_full_clean = multi_res_featurize(clean_clip, drop_speech_band=False)
    f_full_speech = multi_res_featurize(clean_clip + speech, drop_speech_band=False)
    assert f_full_clean.shape[1] == FULLBAND_FEAT_DIM
    # Fullband representation changes substantially when speech is added
    assert np.max(np.abs(f_full_speech - f_full_clean)) > 10.0

    f_drop_clean = multi_res_featurize(clean_clip, drop_speech_band=True)
    f_drop_speech = multi_res_featurize(clean_clip + speech, drop_speech_band=True)
    assert f_drop_clean.shape[1] == PRIVACY_FEAT_DIM
    # Speech-band dropped multi-res + spectral flux representation is invariant to in-band speech!
    assert np.allclose(f_drop_clean, f_drop_speech, atol=1e-4)


# --- 2. PyTorch ConstrainedBioesCrf & TransformerBioesCrfTagger tests ---
def test_pytorch_constrained_bioes_crf_partition_viterbi_and_mask_invariance() -> None:
    torch = pytest.importorskip("torch")
    from protocol.neural_tagger import ConstrainedBioesCrf

    torch.manual_seed(7)
    crf = ConstrainedBioesCrf(labels=CORE_LABELS)
    with torch.no_grad():
        crf.transitions.normal_(0.0, 0.7)
        crf.start_scores.normal_(0.0, 0.5)
        crf.end_scores.normal_(0.0, 0.5)

    emit = torch.randn(2, 5, 17)
    # Inject adversarial spikes on illegal start (I-Amount) and illegal end (B-Speed)
    s2i = crf.s2i
    emit[0, 0, s2i["I-Amount"]] = 250.0
    emit[0, 2, s2i["B-Speed"]] = 250.0
    mask = torch.tensor(
        [
            [True, True, True, False, False],
            [True, True, True, True, True],
        ],
        dtype=torch.bool,
    )

    log_z = crf.forward_log_partition(emit, mask=mask)
    paths, vit_scores = crf.viterbi_decode(emit, mask=mask)

    assert len(paths[0]) == 3 and len(paths[1]) == 5
    for p in paths:
        assert verify_legal_bioes_path(p, CORE_LABELS)

    # Cross-check sequence 0 (unpadded length 3) against pure-Python reference
    ref_log_z = forward_log_partition_reference(
        emit[0, :3].tolist(),
        crf.transitions.detach().tolist(),
        crf.start_scores.detach().tolist(),
        crf.end_scores.detach().tolist(),
        labels=CORE_LABELS,
    )
    ref_path, ref_sc = viterbi_decode_reference(
        emit[0, :3].tolist(),
        crf.transitions.detach().tolist(),
        crf.start_scores.detach().tolist(),
        crf.end_scores.detach().tolist(),
        labels=CORE_LABELS,
    )
    assert float(log_z[0].item()) == pytest.approx(ref_log_z, abs=1e-4)
    assert vit_scores[0] == pytest.approx(ref_sc, abs=1e-4)
    assert paths[0] == ref_path

    # Gold NLL is strictly >= 0 and Viterbi >= any legal path score
    padded_vit_tags = torch.zeros((2, 5), dtype=torch.long)
    padded_vit_tags[0, :3] = torch.tensor(paths[0])
    padded_vit_tags[1, :5] = torch.tensor(paths[1])
    seq_sc = crf.sequence_score(emit, padded_vit_tags, mask=mask)
    assert torch.allclose(seq_sc, torch.tensor(vit_scores), atol=1e-4)
    assert torch.all(log_z >= seq_sc - 1e-5)
    assert float(crf.neg_log_likelihood(emit, padded_vit_tags, mask=mask).item()) >= -1e-5

    # Mask padding invariance: mutating masked tail positions [3:5] on batch item 0 has zero effect
    emit_corrupted = emit.clone()
    emit_corrupted[0, 3:, :] = 999.0
    log_z_corr = crf.forward_log_partition(emit_corrupted, mask=mask)
    paths_corr, vit_corr = crf.viterbi_decode(emit_corrupted, mask=mask)
    assert torch.allclose(log_z, log_z_corr, atol=1e-5)
    assert paths == paths_corr
    assert vit_scores == pytest.approx(vit_corr, abs=1e-5)


def test_transformer_bioes_crf_tagger_offsets_units_and_leakage_guard(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from protocol.neural_tagger import TransformerBioesCrfTagger

    train_dir = tmp_path / "train"
    dev_dir = tmp_path / "dev"
    test_dir = tmp_path / "test"

    train_docs = [
        (
            "Step 1:\nAdd 200 µL lysis buffer, incubate at 37 °C for 15 min, and spin at 12,000 x g.",
            [("Amount", "200 µL"), ("Temperature", "37 °C"), ("Time", "15 min"), ("Speed", "12,000 x g")],
        ),
        (
            "Step 2:\nTransfer 50 uL supernatant, heat at 95 °C for 5 min, then centrifuge at 3000 rpm.",
            [("Amount", "50 uL"), ("Temperature", "95 °C"), ("Time", "5 min"), ("Speed", "3000 rpm")],
        ),
        (
            "Step 3:\nAdd 200 µL wash buffer, incubate at 37 °C for 15 min, and spin at 12,000 x g.",
            [("Amount", "200 µL"), ("Temperature", "37 °C"), ("Time", "15 min"), ("Speed", "12,000 x g")],
        ),
    ]
    for i, (txt, sps) in enumerate(train_docs):
        _write_brat_pair(train_dir, f"tr_{i}", txt, sps)

    _write_brat_pair(
        dev_dir,
        "dv_0",
        "Step 1:\nAdd 200 µL elution buffer, incubate at 37 °C for 15 min, and spin at 12,000 x g.",
        [("Amount", "200 µL"), ("Temperature", "37 °C"), ("Time", "15 min"), ("Speed", "12,000 x g")],
    )
    _write_brat_pair(
        test_dir,
        "te_0",
        "Step 1:\nAdd 200 µL elution buffer, incubate at 37 °C for 15 min, and centrifuge at 3000 rpm.",
        [("Amount", "200 µL"), ("Temperature", "37 °C"), ("Time", "15 min"), ("Speed", "3000 rpm")],
    )

    tagger = TransformerBioesCrfTagger(
        encoder_name_or_path=TINY_OFFLINE_ENCODER,
        encoder_lr=2.0e-3,
        head_lr=5.0e-3,
        epochs=18,
        batch_size=2,
        seed=0,
        device="cpu",
    ).fit(train_dir, dev_folder=dev_dir)

    assert tagger.is_fitted
    assert tagger.best_dev_epoch_ is not None

    sample_text = "Step 1:\nAdd 200 µL lysis buffer, incubate at 37 °C for 15 min, and spin at 12,000 x g."
    pred_spans = tagger.find_spans(sample_text)
    assert len(pred_spans) >= 3
    for lbl, s, e in pred_spans:
        assert lbl in CORE_LABELS
        assert 0 <= s < e <= len(sample_text)
        assert sample_text[s:e] == sample_text[s:e].strip()

    quantities = {q.label: q for q in tagger.parse_quantities(sample_text)}
    if "Amount" in quantities:
        assert quantities["Amount"].canonical_unit == "uL"
        assert quantities["Amount"].canonical_value == pytest.approx(200.0)
    if "Temperature" in quantities:
        assert quantities["Temperature"].canonical_unit == "C"
        assert quantities["Temperature"].canonical_value == pytest.approx(37.0)

    # Zero-leakage guard blocks evaluating train split when forbid_train_overlap=True
    with pytest.raises(ValueError, match="Data leakage detected"):
        tagger.evaluate_folder(train_dir, forbid_train_overlap=True)

    test_res = tagger.evaluate_folder(test_dir, forbid_train_overlap=True)
    assert test_res["train_overlap_documents"] == 0
    assert test_res["unseen_text_protocols"] == 1
    assert float(test_res["micro"]["F1_exact"]) >= 0.75


# --- 3. MultiResSpectralConvNeXtDetector speech invariance & window_s streaming guard ---
def test_convnext_detector_speech_invariance_bundle_and_window_mismatch(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from acoustic.spectral_convnext import MultiResSpectralConvNeXtDetector

    rng = np.random.default_rng(108)
    train_wavs = [_synth_machine_clip(rng, anomaly=False, seconds=4.0) for _ in range(10)]
    norm_test_wavs = [_synth_machine_clip(rng, anomaly=False, seconds=4.0) for _ in range(6)]
    anom_test_wavs = [_synth_machine_clip(rng, anomaly=True, seconds=4.0) for _ in range(6)]

    det = MultiResSpectralConvNeXtDetector(
        dims=(16, 32, 48),
        epochs=6,
        batch_size=8,
        subspace_dim=16,
        knn_k=2,
        seed=0,
        device="cpu",
    ).fit_waveforms(train_wavs, drop_speech_band=True)

    assert det.speech_band_dropped_ is True
    assert det.n_mels_ == PRIVACY_FEAT_DIM

    # Dimension mismatch guard rejects fullband features
    with pytest.raises(ValueError, match="dimension mismatch"):
        det.score(multi_res_featurize(norm_test_wavs[0], drop_speech_band=False))

    # Speech-band zeroing invariance on end-to-end detector score
    speech = _inband_speech_distractor(norm_test_wavs[0].size)
    s_clean = det.score_waveform(norm_test_wavs[0], drop_speech_band=True)
    s_with_speech = det.score_waveform(norm_test_wavs[0] + speech, drop_speech_band=True)
    assert s_clean == pytest.approx(s_with_speech, abs=1e-3)

    # Strong anomaly discrimination on unseen clips
    y = [0] * len(norm_test_wavs) + [1] * len(anom_test_wavs)
    scores = [det.score_waveform(w, drop_speech_band=True) for w in (norm_test_wavs + anom_test_wavs)]
    assert roc_auc_score(y, scores) >= 0.90

    # Window-matched 2.0 s OOF chunk conformal calibration + non-pickle bundle + mismatch guard
    tr_feats = [multi_res_featurize(w, drop_speech_band=True) for w in train_wavs]
    tr_chunks = [
        [multi_res_featurize(ch, drop_speech_band=True) for ch in slice_wav_chunks(w, 2.0, 1.0, sr=SR)]
        for w in train_wavs
    ]
    thr, mode = calibrate_streaming_with_mode(
        det,
        window_s=2.0,
        hop_s=1.0,
        quantile=0.98,
        drop_speech_band=True,
        train_mels=tr_feats,
        train_chunk_mels=tr_chunks,
    )
    assert mode == "oof_chunk_conformal"
    assert det.calibration_window_s_ == pytest.approx(2.0)
    assert det.calibration_hop_s_ == pytest.approx(1.0)

    bundle_path = save_detector_bundle(
        tmp_path / "convnext_2s.npz",
        det,
        threshold=thr,
        calibration_mode=mode,
        quantile=0.98,
    )
    loaded_det, meta = load_detector_bundle(bundle_path)
    assert meta["calibration_window_s"] == pytest.approx(2.0)
    assert meta["drop_speech_band"] is True
    assert loaded_det.score_waveform(anom_test_wavs[0], drop_speech_band=True) == pytest.approx(
        det.score_waveform(anom_test_wavs[0], drop_speech_band=True), abs=1e-4
    )

    # Mismatched window_s=1.0 must fail closed with ValueError
    with pytest.raises(ValueError, match="calibration_window_s"):
        list(
            monitor_stream(
                [norm_test_wavs[0]],
                loaded_det,
                threshold=meta["threshold"],
                protocol_id="w8-stream",
                step=1,
                instrument_id="fan-01",
                window_s=1.0,
                hop_s=0.5,
            )
        )

    # Matched window_s=2.0 succeeds and flags anomalous stream while keeping zero raw audio
    anom_events = list(
        monitor_stream(
            [anom_test_wavs[0]],
            loaded_det,
            threshold=meta["threshold"],
            protocol_id="w8-stream",
            step=2,
            instrument_id="fan-01",
            window_s=2.0,
            hop_s=1.0,
            flush_tail=False,
        )
    )
    assert len(anom_events) == 3
    assert any(ev.flagged for ev in anom_events)
    assert all(ev.raw_audio_kept is False and ev.raw_audio_saved is False for ev in anom_events)


# --- 4. End-to-end --smoke tests for both GPU scripts ---
def test_gpu_training_scripts_smoke_end_to_end(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from scripts.train_dcase_gpu import main as dcase_gpu_main
    from scripts.train_wlp_gpu import main as wlp_gpu_main

    wlp_out = tmp_path / "wlp_smoke.json"
    rc_wlp = wlp_gpu_main(
        [
            "--train",
            str(tmp_path / "nonexistent_wlp" / "train"),
            "--smoke",
            "--smoke-tiny-encoder",
            "--device",
            "cpu",
            "--out",
            str(wlp_out),
        ]
    )
    assert rc_wlp == 0
    wlp_payload = json.loads(wlp_out.read_text(encoding="utf-8"))
    assert wlp_payload["smoke"] is True
    assert wlp_payload["hyperparameters"]["crf_states"] == 17
    assert "test" in wlp_payload["scibert_bioes_crf_summary"]

    dcase_out = tmp_path / "dcase_smoke.json"
    rc_dcase = dcase_gpu_main(
        [
            "--data",
            str(tmp_path / "nonexistent_dcase"),
            "--machines",
            "fan",
            "valve",
            "--smoke",
            "--workers",
            "2",
            "--device",
            "cpu",
            "--out",
            str(dcase_out),
        ]
    )
    assert rc_dcase == 0
    dcase_payload = json.loads(dcase_out.read_text(encoding="utf-8"))
    assert dcase_payload["smoke"] is True
    assert len(dcase_payload["summary"]) == 2
    drop_rows = [r for r in dcase_payload["seed_rows"] if r["drop_speech_band"] is True]
    assert all(r["calibration_mode"] == "oof_chunk_conformal" for r in drop_rows)
