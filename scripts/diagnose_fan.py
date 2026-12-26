"""Fan below-chance AUC_source diagnostics on DCASE 2023 Task 2 dev (#49).

Three CPU diagnostics for one machine (default ``fan``):

1. Per-band single-feature AUC: for each of the 64 fullband mel bands, the
   clip-mean log-mel energy is scored as ``+x`` and ``-x`` (both directions,
   picked post hoc on test labels, so an optimistic upper bound) and as the
   label-free train-referenced deviation ``|x - mu_train| / sd_train``. The same
   is repeated on the speech-dropped front end (pre-STFT notch, retained bands
   only). Contiguous band ranges with a source AUC >= ``--range-threshold`` in
   either direction are listed.
2. Attribute breakdown: test clips are split by the attribute tokens in the
   file name (``..._m-n_X.wav``). Per attribute value it reports training
   counts, pooled kNN (the committed ``knn``) score statistics and AUCs, plus a
   kNN whose memory bank holds only training clips with the same attribute.
3. ConvNeXt ablation (``--convnext-epochs > 0``, needs ``torch``): fits
   :class:`MultiResSpectralConvNeXtDetector` with both normalization branches,
   with the per-clip instance-normalized branch only, and with the global
   normalized branch only, and scores the fused score and each head
   (subspace kNN, masked reconstruction, Mahalanobis) on its own.

Usage::

    python scripts/diagnose_fan.py --data data/dcase2023 --out results/dcase2023_fan_diagnostics.json
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acoustic.domain_knn import domain_knn_scores  # noqa: E402
from acoustic.evaluate import _validate_machine_dirs, metrics  # noqa: E402
from acoustic.features import MEL_CENTERS_HZ, MEL_EDGES_HZ, clip_vector, load_wav, log_mel, speech_band_mask  # noqa: E402

SPEECH_DROPPED_BEST_HMEAN = 0.5449  # gaussian, results/dcase2023_cpu.json


def parse_attributes(name: str) -> Dict[str, str]:
    """``section_00_source_test_normal_0000_m-n_X.wav`` -> ``{"m-n": "X"}``.

    Tokens after the 4-digit clip index alternate key / value. A trailing
    unpaired token is stored under ``"_"``.
    """
    parts = Path(name).stem.split("_")
    idx = next((i for i, p in enumerate(parts) if p.isdigit() and len(p) == 4 and i >= 4), None)
    if idx is None:
        return {}
    rest = parts[idx + 1:]
    out = {rest[i]: rest[i + 1] for i in range(0, len(rest) - 1, 2)}
    if len(rest) % 2:
        out["_"] = rest[-1]
    return out


def attribute_key(name: str) -> str:
    attrs = parse_attributes(name)
    return ",".join(f"{k}={v}" for k, v in sorted(attrs.items())) or "none"


def _auc(y: np.ndarray, s: np.ndarray) -> Optional[float]:
    return float(roc_auc_score(y, s)) if 0 < int(y.sum()) < len(y) else None


def _r(v: Optional[float]) -> Optional[float]:
    return None if v is None else round(float(v), 4)


def single_feature_aucs(names: Sequence[str], x: np.ndarray, mu: float, sd: float) -> Dict[str, float]:
    """Source / target AUC of ``+x``, ``-x`` and the label-free ``|x - mu| / sd``."""
    pos = metrics(list(names), x)
    dev = metrics(list(names), np.abs(x - mu) / max(sd, 1e-8))
    return {
        "auc_source_pos": round(pos["auc_source"], 4),
        "auc_source_neg": round(1.0 - pos["auc_source"], 4),
        "auc_target_pos": round(pos["auc_target"], 4),
        "auc_target_neg": round(1.0 - pos["auc_target"], 4),
        "auc_source_abs_dev": round(dev["auc_source"], 4),
        "auc_target_abs_dev": round(dev["auc_target"], 4),
    }


def per_band_table(train_means: np.ndarray, test_means: np.ndarray, test_names: Sequence[str],
                   band_ids: Sequence[int]) -> List[Dict]:
    mu, sd = train_means.mean(axis=0), train_means.std(axis=0)
    retained = speech_band_mask()
    groups = {f"test_{d}_{c}": np.array([f"_{d}_" in n and f"_{c}_" in n for n in test_names])
              for d in ("source", "target") for c in ("normal", "anomaly")}
    rows = []
    for col, b in enumerate(band_ids):
        row = {"band": int(b), "center_hz": round(float(MEL_CENTERS_HZ[b]), 1),
               "edges_hz": [round(float(e), 1) for e in MEL_EDGES_HZ[b]],
               "retained_when_speech_dropped": bool(retained[b])}
        row.update(single_feature_aucs(test_names, test_means[:, col], float(mu[col]), float(sd[col])))
        row["mean_db"] = {"train_normal": round(float(mu[col]), 2),
                          **{g: round(float(test_means[m, col].mean()), 2) for g, m in groups.items()}}
        rows.append(row)
    return rows


def contiguous_ranges(rows: Sequence[Dict], key_fn, threshold: float) -> List[Dict]:
    """Runs of adjacent bands where ``key_fn(row) >= threshold``."""
    out: List[Dict] = []
    run: List[Dict] = []
    for r in list(rows) + [None]:
        if r is not None and key_fn(r) >= threshold and (not run or r["band"] == run[-1]["band"] + 1):
            run.append(r)
            continue
        if run:
            out.append({"bands": [run[0]["band"], run[-1]["band"]],
                        "hz": [run[0]["edges_hz"][0], run[-1]["edges_hz"][1]],
                        "max_value": round(max(key_fn(x) for x in run), 4),
                        "all_retained_when_speech_dropped": all(x["retained_when_speech_dropped"] for x in run)})
        run = [r] if r is not None and key_fn(r) >= threshold else []
    return out


def _best(rows: Sequence[Dict], key: str, where=lambda r: True) -> Optional[Dict]:
    cand = [r for r in rows if where(r)]
    if not cand:
        return None
    r = max(cand, key=lambda x: x[key])
    return {"band": r["band"], "center_hz": r["center_hz"], "value": r[key]}


def band_summary(rows: Sequence[Dict], threshold: float) -> Dict:
    two_sided = lambda r: max(r["auc_source_pos"], r["auc_source_neg"])  # noqa: E731
    ret = lambda r: r["retained_when_speech_dropped"]  # noqa: E731
    out = {}
    for key in ("auc_source_pos", "auc_source_neg", "auc_source_abs_dev"):
        out[f"best_{key}_all_bands"] = _best(rows, key)
        out[f"best_{key}_retained_bands"] = _best(rows, key, ret)
        out[f"best_{key}_speech_band"] = _best(rows, key, lambda r: not ret(r))
    out[f"source_auc_ranges_either_direction_ge_{threshold}"] = contiguous_ranges(rows, two_sided, threshold)
    out[f"source_auc_ranges_pos_ge_{threshold}"] = contiguous_ranges(rows, lambda r: r["auc_source_pos"], threshold)
    out[f"source_auc_ranges_neg_ge_{threshold}"] = contiguous_ranges(rows, lambda r: r["auc_source_neg"], threshold)
    return out


def attribute_breakdown(train_X: np.ndarray, train_names: Sequence[str], test_X: np.ndarray,
                        test_names: Sequence[str], k: int) -> Dict:
    """Pooled kNN score statistics per attribute value, plus a same-attribute-bank kNN."""
    tr_attr = np.array([attribute_key(n) for n in train_names])
    te_attr = np.array([attribute_key(n) for n in test_names])
    y = np.array(["_anomaly_" in n for n in test_names], dtype=int)
    src = np.array(["_source_" in n for n in test_names], dtype=bool)
    pooled = domain_knn_scores(train_X, None, test_X, k=k, density_norm=False)
    # Same-attribute bank, standardized with pooled training statistics so scales stay comparable.
    mu, sd = train_X.mean(axis=0), train_X.std(axis=0) + 1e-8
    Xs, Qs = (train_X - mu) / sd, (test_X - mu) / sd
    same = np.empty(len(test_names))
    for a in sorted(set(te_attr.tolist())):
        rows = te_attr == a
        bank = Xs[tr_attr == a] if np.any(tr_attr == a) else Xs
        same[rows] = domain_knn_scores(bank, None, Qs[rows], k=k, density_norm=False, standardize=False)
    nn_idx = NearestNeighbors(n_neighbors=min(k, len(Xs))).fit(Xs).kneighbors(Qs, return_distance=False)
    nn_agree = (tr_attr[nn_idx] == te_attr[:, None]).mean(axis=1)
    normal_rank = np.argsort(np.argsort(-pooled))  # 0 = highest score
    top_q = normal_rank < int(np.ceil(0.25 * len(pooled)))
    per = {}
    for a in sorted(set(te_attr.tolist())):
        m = te_attr == a
        nrm, anm = m & (y == 0), m & (y == 1)
        per[a] = {
            "domain": "source" if src[m].all() else ("target" if not src[m].any() else "mixed"),
            "n_train": int(np.sum(tr_attr == a)),
            "n_test_normal": int(nrm.sum()), "n_test_anomaly": int(anm.sum()),
            "pooled_knn_score_median_normal": _r(np.median(pooled[nrm])) if nrm.any() else None,
            "pooled_knn_score_median_anomaly": _r(np.median(pooled[anm])) if anm.any() else None,
            "pooled_knn_auc_within_attribute": _r(_auc(y[m], pooled[m])),
            "same_attribute_bank_knn_auc_within_attribute": _r(_auc(y[m], same[m])),
            "normal_clips_in_top_quartile_of_all_test_scores": int(np.sum(nrm & top_q)),
            "pooled_knn_neighbors_sharing_attribute": _r(nn_agree[m].mean()),
        }
    out = {"attribute_counts_train": {a: int(np.sum(tr_attr == a)) for a in sorted(set(tr_attr.tolist()))},
           "per_attribute": per}
    for dom_name, dm in (("source", src), ("target", ~src)):
        out[f"pooled_knn_auc_{dom_name}"] = _r(_auc(y[dm], pooled[dm]))
        out[f"same_attribute_bank_knn_auc_{dom_name}"] = _r(_auc(y[dm], same[dm]))
        # Within-attribute AUC averaged over values removes the between-attribute offset.
        vals = [per[a]["pooled_knn_auc_within_attribute"] for a in per
                if per[a]["domain"] == dom_name and per[a]["pooled_knn_auc_within_attribute"] is not None]
        out[f"pooled_knn_mean_within_attribute_auc_{dom_name}"] = _r(np.mean(vals)) if vals else None
    return out


def low_band_ids(hi_hz: float = 300.0) -> np.ndarray:
    """Retained mel bands whose upper edge lies below ``hi_hz`` (the ``[0, 255] Hz`` block)."""
    return np.flatnonzero(speech_band_mask() & (MEL_EDGES_HZ[:, 1] <= hi_hz))


def low_band_level_scores(train_mels: Sequence[np.ndarray], test_mels: Sequence[np.ndarray],
                          band_ids: Sequence[int]) -> np.ndarray:
    """One-sided level increase: mean over ``band_ids`` of ``(x - mu_train) / sd_train`` on clip means."""
    tr = np.stack([np.asarray(m)[:, band_ids].mean(axis=0) for m in train_mels])
    te = np.stack([np.asarray(m)[:, band_ids].mean(axis=0) for m in test_mels])
    mu, sd = tr.mean(axis=0), tr.std(axis=0) + 1e-8
    return ((te - mu) / sd).mean(axis=1)


def rescore_with_low_band(data: Path, machines: Sequence[str], fan_machine: str, cpu_rows: Sequence[Dict]) -> Dict:
    """Speech-dropped harmonic mean with the low-band feature on ``fan_machine`` and committed ``gaussian`` rows
    elsewhere, plus the low-band feature on every machine for reference."""
    from scipy.stats import hmean

    ids = low_band_ids()
    cols = np.searchsorted(np.flatnonzero(speech_band_mask()), ids)  # columns in the speech-dropped mel
    per: Dict[str, Dict[str, float]] = {}
    for m in machines:
        train, test = _validate_machine_dirs(data, m)
        tr = [log_mel(load_wav(p), True) for p in train]
        te = [log_mel(load_wav(p), True) for p in test]
        s = low_band_level_scores(tr, te, cols)
        per[m] = {kk: round(v, 4) for kk, v in metrics([p.name for p in test], s).items()}
    gauss = {r["machine"]: r for r in cpu_rows if r["detector"] == "gaussian" and r["drop_speech_band"]}
    keys = ("auc_source", "auc_target", "pauc")
    mixed = [per[m][kk] if m == fan_machine else gauss[m][kk] for m in machines for kk in keys]
    return {
        "feature": "mean signed z-score of clip-mean log-mel energy over retained bands "
                   f"{ids.tolist()} ([0, 255] Hz), speech-dropped front end",
        "per_machine": per,
        "hmean_low_band_all_machines": round(float(hmean([per[m][kk] for m in machines for kk in keys])), 4),
        f"hmean_low_band_on_{fan_machine}_gaussian_elsewhere": round(float(hmean(mixed)), 4),
        "committed_best_speech_dropped_hmean": SPEECH_DROPPED_BEST_HMEAN,
        "selection_note": "the band block and the upward direction were identified on the same fan test clips",
    }


def _component_clip_scores(det, feats: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
    """Mean-pooled per-clip fused score and each head's raw score."""
    from acoustic.spectral_convnext import _slice_temporal_patches_4ch, _unpack_to_4channel

    patches, spans = [], []
    for f in feats:
        ps = _slice_temporal_patches_4ch(_unpack_to_4channel(f), window_frames=det.window_frames,
                                         hop_frames=det.hop_frames)
        spans.append((len(patches), len(patches) + len(ps)))
        patches.extend(ps)
    recon, desc = det._encode_and_recon_patches(patches)
    fused = det._project_and_score_descriptors(recon, desc)
    desc_std = (desc - det.desc_mu_) / det.desc_sd_
    sub = ((desc_std - det.pca_mean_) @ det.pca_components_.T).astype(np.float64)
    white = ((sub - det.lw_location_) @ det.whitening_mat_).astype(np.float32)
    d_nn, _ = det._nn_.kneighbors(white, n_neighbors=det.effective_k_)
    heads = {"fused": fused, "knn_head": d_nn.mean(axis=1), "recon_head": recon,
             "mahalanobis_head": np.linalg.norm(white.astype(np.float64), axis=1)}
    return {h: np.array([v[a:b].mean() for a, b in spans]) for h, v in heads.items()}


def convnext_ablation(tr_w, te_w, test_names, drop: bool, epochs: int, seed: int) -> Dict:
    from acoustic.spectral_convnext import MultiResSpectralConvNeXtDetector, batched_multi_res_featurize

    class _Branch(MultiResSpectralConvNeXtDetector):
        def __init__(self, branch: str, **kw):
            super().__init__(**kw)
            self.branch = branch

        def _dual_normalize_batch(self, x_4ch):
            out = super()._dual_normalize_batch(x_4ch)
            if self.branch == "instance_only":
                out[:, 4:] = 0.0
            elif self.branch == "global_only":
                out[:, :4] = 0.0
            return out

    tr_f = batched_multi_res_featurize(tr_w, drop, device="cpu")
    te_f = batched_multi_res_featurize(te_w, drop, device="cpu")
    out = {}
    for branch in ("both", "instance_only", "global_only"):
        det = _Branch(branch, epochs=epochs, seed=seed, device="cpu", max_patches=6000)
        t0 = time.perf_counter()
        det.fit(tr_f)
        fit_s = time.perf_counter() - t0
        comps = _component_clip_scores(det, te_f)
        out[branch] = {h: {kk: round(v, 4) for kk, v in metrics(list(test_names), s).items()}
                       for h, s in comps.items()}
        out[branch]["fit_s"] = round(fit_s, 1)
        print("convnext", "dropped" if drop else "fullband", branch,
              {h: out[branch][h]["auc_source"] for h in comps}, flush=True)
    return out


def run(data: Path, machine: str, k: int, threshold: float, convnext_epochs: int, convnext_modes: Sequence[str],
        seed: int) -> Dict:
    train, test = _validate_machine_dirs(data, machine)
    tr_names, te_names = [p.name for p in train], [p.name for p in test]
    tr_w = [load_wav(p) for p in train]
    te_w = [load_wav(p) for p in test]
    res: Dict = {"n_train": len(train), "n_test": len(test)}
    retained_ids = np.flatnonzero(speech_band_mask())
    for drop in (False, True):
        mode = "speech_dropped" if drop else "fullband"
        tr_mel = [log_mel(w, drop) for w in tr_w]
        te_mel = [log_mel(w, drop) for w in te_w]
        tr_mean = np.stack([m.mean(axis=0) for m in tr_mel])
        te_mean = np.stack([m.mean(axis=0) for m in te_mel])
        band_ids = retained_ids if drop else np.arange(tr_mean.shape[1])
        rows = per_band_table(tr_mean, te_mean, te_names, band_ids)
        level_tr, level_te = tr_mean.mean(axis=1), te_mean.mean(axis=1)
        tr_X = np.stack([clip_vector(m, pooling="mean") for m in tr_mel])
        te_X = np.stack([clip_vector(m, pooling="mean") for m in te_mel])
        res[mode] = {
            "per_band": rows,
            "summary": band_summary(rows, threshold),
            "broadband_mean_level": single_feature_aucs(te_names, level_te, float(level_tr.mean()),
                                                        float(level_tr.std())),
            "attributes": attribute_breakdown(tr_X, tr_names, te_X, te_names, k),
        }
        print(mode, json.dumps(res[mode]["summary"]), flush=True)
    if convnext_epochs > 0:
        res["convnext_ablation"] = {"epochs": convnext_epochs, "seed": seed, "device": "cpu"}
        for mode in convnext_modes:
            res["convnext_ablation"][mode] = convnext_ablation(tr_w, te_w, te_names, mode == "speech_dropped",
                                                               convnext_epochs, seed)
    return res


def kill_check(res: Dict, threshold_success: float = 0.60, threshold_kill: float = 0.55) -> Dict:
    """Evaluate the #49 success / kill criteria on retained-band single features."""
    vals = []
    for mode in ("fullband", "speech_dropped"):
        for r in res[mode]["per_band"]:
            if r["retained_when_speech_dropped"]:
                vals.append((max(r["auc_source_pos"], r["auc_source_neg"], r["auc_source_abs_dev"]),
                             mode, r["band"]))
    best, mode, band = max(vals)
    return {"best_retained_band_source_auc": round(best, 4), "mode": mode, "band": band,
            "reaches_success_threshold": best >= threshold_success,
            "kill_criterion_met": best <= threshold_kill,
            "success_threshold": threshold_success, "kill_threshold": threshold_kill}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/dcase2023"))
    ap.add_argument("--machine", default="fan")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--range-threshold", type=float, default=0.60)
    ap.add_argument("--convnext-epochs", type=int, default=0, help="0 skips the ConvNeXt ablation")
    ap.add_argument("--convnext-modes", nargs="+", default=["fullband"], choices=["fullband", "speech_dropped"])
    ap.add_argument("--rescore-machines", nargs="+", default=["fan", "valve", "bearing"])
    ap.add_argument("--cpu-results", type=Path, default=Path("results/dcase2023_cpu.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=Path, default=Path("results/dcase2023_fan_diagnostics.json"))
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        with threadpool_limits(limits=args.threads):
            if args.convnext_epochs > 0:
                import torch

                torch.set_num_threads(args.threads)
            res = run(args.data, args.machine, args.k, args.range_threshold, args.convnext_epochs,
                      args.convnext_modes, args.seed)
            criteria = kill_check(res)
            if criteria["reaches_success_threshold"]:
                cpu_rows = json.loads(args.cpu_results.read_text(encoding="utf-8"))["rows"]
                res["low_band_rescore"] = rescore_with_low_band(args.data, args.rescore_machines, args.machine,
                                                                cpu_rows)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out = {"issue": 49, "dataset": "DCASE 2023 Task 2 dev (Zenodo 7882613, CC BY 4.0)", "machine": args.machine,
           "feature": "clip-mean log-mel energy per band (N_FFT=1024, hop=512, 64 HTK mel bands)",
           "direction_note": "pos/neg directions are chosen post hoc on test labels (optimistic upper bound); "
                             "abs_dev is label-free (train mean/std)",
           "retained_bands_hz_when_dropped": [[0, 255], [3464, 8000]], "k": args.k,
           "cpu": platform.processor() or platform.machine(), "threads": args.threads,
           **res, "criteria": criteria, "elapsed_s": round(time.time() - t0, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out["criteria"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
