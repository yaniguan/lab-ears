"""Pooled vs domain-wise kNN on DCASE 2023 Task 2 dev (#44).

Three kNN arms on fixed-length clip vectors:

* ``pooled``: one memory bank over all normal training clips, no density
  normalization (on log-mel clip vectors this is the committed ``knn``);
* ``domain_raw``: one bank per domain (source / target), score = min over domains;
* ``domain_density``: as above with per-domain local density normalization.

Two feature families:

* log-mel (default): mean+std clip vectors from ``acoustic.features``, for
  fullband and speech-dropped input;
* ``--embeddings DIR``: cached encoder embeddings written by
  ``scripts/extract_beats_embeddings.py`` (``DIR/{fullband,notched}/<machine>.npz``).
  Layer-wise arrays are scanned with :func:`select_layer_on_source`, which
  only looks at source-domain test clips.

Per machine it reports AUC_source, AUC_target and pAUC, and per arm the
harmonic mean over machines with a bootstrap CI (test clips resampled within
each machine, stratified by domain x label). For ``--streaming-machines``
(default ``valve``) it also reports false alarms per hour on 2 s chunks with
the threshold calibrated on clip-grouped out-of-fold 2 s training chunks.

Usage::

    python -m acoustic.fetch_dcase2023 --machines fan valve bearing
    python scripts/benchmark_domain_knn.py --out results/dcase2023_domain_knn.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.stats import hmean
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acoustic.domain_knn import chunk_streaming_false_alarms, domain_from_name, domain_knn_scores  # noqa: E402
from acoustic.embedding_knn import select_layer_on_source  # noqa: E402
from acoustic.evaluate import _validate_machine_dirs, metrics  # noqa: E402
from acoustic.features import SR, clip_vector, load_wav, log_mel, slice_wav_chunks  # noqa: E402

ARMS = {
    "pooled": dict(domain_aware=False, density_norm=False),
    "domain_raw": dict(domain_aware=True, density_norm=False),
    "domain_density": dict(domain_aware=True, density_norm=True),
}
COMMITTED_BASELINES = {"autoencoder_fullband_hmean": 0.5617, "gaussian_speech_dropped_hmean": 0.5449,
                       "valve_gaussian_streaming_false_alarms_per_hour": 43.2}


def hmean_over(per_machine: Dict[str, Dict[str, float]]) -> float:
    return float(hmean([v for r in per_machine.values() for v in (r["auc_source"], r["auc_target"], r["pauc"])]))


def bootstrap_ci(scores: Dict[str, np.ndarray], names: Dict[str, List[str]], n_boot: int, seed: int) -> List[float]:
    rng = np.random.default_rng(seed)
    strata = {}
    for m, ns in names.items():
        keys = np.array([("_source_" in n, "_anomaly_" in n) for n in ns])
        strata[m] = [np.nonzero((keys[:, 0] == a) & (keys[:, 1] == b))[0] for a in (True, False) for b in (True, False)]
    vals = []
    for _ in range(n_boot):
        pm = {}
        for m, groups in strata.items():
            idx = np.concatenate([rng.choice(g, size=g.size, replace=True) for g in groups if g.size])
            pm[m] = metrics([names[m][i] for i in idx], scores[m][idx])
        vals.append(hmean_over(pm))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def arm_scores(train_X, train_names, test_X, k: int) -> Dict[str, np.ndarray]:
    dom = [domain_from_name(n) for n in train_names]
    return {arm: domain_knn_scores(train_X, dom if cfg["domain_aware"] else None, test_X, k=k,
                                   density_norm=cfg["density_norm"])
            for arm, cfg in ARMS.items()}


def arm_streaming(train_X, train_names, stream: Dict[str, np.ndarray], test_names, k: int) -> Dict[str, Dict]:
    dom = [domain_from_name(n) for n in train_names]
    out = {}
    for arm, cfg in ARMS.items():
        r = chunk_streaming_false_alarms(
            train_X, dom if cfg["domain_aware"] else None, stream["train_chunk_X"], stream["train_chunk_clip"],
            stream["test_chunk_X"], stream["test_chunk_clip"], test_names, stream["test_durations_s"],
            k=k, density_norm=cfg["density_norm"])
        clip_scores = np.asarray(r.pop("streaming_clip_scores"))
        r["streaming_pauc"] = round(metrics(list(test_names), clip_scores)["pauc"], 4)
        out[arm] = r
    return out


def summarize(per: Dict[str, Dict[str, Dict]], scores, names, machines, n_boot: int) -> Dict[str, Dict]:
    return {
        arm: {"per_machine": per[arm], "hmean": round(hmean_over(per[arm]), 4),
              "hmean_bootstrap_95_ci": bootstrap_ci(scores[arm], names, n_boot, seed=11),
              "machines_with_target_auc_below_0_5": [m for m in machines if per[arm][m]["auc_target"] < 0.5]}
        for arm in ARMS
    }


def _logmel_chunk_vectors(wavs: Sequence[np.ndarray], drop: bool, window_s: float, hop_s: float):
    X, clip = [], []
    for i, w in enumerate(wavs):
        for ch in slice_wav_chunks(w, window_s, hop_s, sr=SR):
            X.append(clip_vector(log_mel(ch, drop), pooling="mean"))
            clip.append(i)
    return np.stack(X), np.asarray(clip)


def run_logmel(data: Path, machines: Sequence[str], n_boot: int, k: int, streaming_machines: Sequence[str],
               window_s: float, hop_s: float) -> Dict:
    out: Dict = {}
    for drop in (False, True):
        mode = "speech_dropped" if drop else "fullband"
        scores: Dict[str, Dict[str, np.ndarray]] = {a: {} for a in ARMS}
        names: Dict[str, List[str]] = {}
        per: Dict[str, Dict[str, Dict[str, float]]] = {a: {} for a in ARMS}
        counts, streaming = {}, {}
        for m in machines:
            train, test = _validate_machine_dirs(data, m)
            tr_w = [load_wav(p) for p in train]
            te_w = [load_wav(p) for p in test]
            tr_X = np.stack([clip_vector(log_mel(w, drop), pooling="mean") for w in tr_w])
            te_X = np.stack([clip_vector(log_mel(w, drop), pooling="mean") for w in te_w])
            tr_names = [p.name for p in train]
            names[m] = [p.name for p in test]
            for arm, s in arm_scores(tr_X, tr_names, te_X, k).items():
                scores[arm][m] = s
                per[arm][m] = {kk: round(v, 4) for kk, v in metrics(names[m], s).items()}
            dom = [domain_from_name(n) for n in tr_names]
            counts[m] = {"n_train_source": dom.count("source"), "n_train_target": dom.count("target"),
                         "n_test": len(test)}
            if m in streaming_machines:
                ctr, ctr_i = _logmel_chunk_vectors(tr_w, drop, window_s, hop_s)
                t0 = time.perf_counter()
                cte, cte_i = _logmel_chunk_vectors(te_w, drop, window_s, hop_s)
                feat_ms = 1000.0 * (time.perf_counter() - t0) / len(cte)
                stream = {"train_chunk_X": ctr, "train_chunk_clip": ctr_i, "test_chunk_X": cte,
                          "test_chunk_clip": cte_i, "test_durations_s": np.array([w.size / SR for w in te_w])}
                streaming[m] = arm_streaming(tr_X, tr_names, stream, names[m], k)
                streaming[m]["chunk_feature_ms_mean"] = round(feat_ms, 3)
                streaming[m]["window_s"], streaming[m]["hop_s"] = window_s, hop_s
            print(mode, m, {a: per[a][m] for a in ARMS}, flush=True)
        out[mode] = summarize(per, scores, names, machines, n_boot)
        out[mode]["train_counts"] = counts
        out[mode]["streaming"] = streaming
    return out


def run_embeddings(emb_dir: Path, machines: Sequence[str], n_boot: int, k: int,
                   layer: Optional[int] = None) -> Dict:
    out: Dict = {}
    for inp in ("fullband", "notched"):
        if not (emb_dir / inp).is_dir():
            continue
        scores: Dict[str, Dict[str, np.ndarray]] = {a: {} for a in ARMS}
        names: Dict[str, List[str]] = {}
        per: Dict[str, Dict[str, Dict[str, float]]] = {a: {} for a in ARMS}
        layers, streaming = {}, {}
        for m in machines:
            z = np.load(emb_dir / inp / f"{m}.npz", allow_pickle=False)
            tr_names = [str(n) for n in z["train_names"]]
            names[m] = [str(n) for n in z["test_names"]]
            tr_X, te_X = z["train_X"], z["test_X"]
            if tr_X.ndim == 3:
                if layer is None:
                    best, aucs = select_layer_on_source(tr_X, [domain_from_name(n) for n in tr_names], te_X,
                                                        names[m], k=k)
                else:
                    best, aucs = int(layer), None
                layers[m] = {"selected_layer": best, "source_auc_by_layer": aucs}
                tr_X, te_X = tr_X[:, best], te_X[:, best]
            for arm, s in arm_scores(tr_X, tr_names, te_X, k).items():
                scores[arm][m] = s
                per[arm][m] = {kk: round(v, 4) for kk, v in metrics(names[m], s).items()}
            if "train_chunk_X" in z.files:
                sel = layers.get(m, {}).get("selected_layer")
                pick = (lambda a: a[:, sel]) if sel is not None else (lambda a: a)
                stream = {"train_chunk_X": pick(z["train_chunk_X"]), "train_chunk_clip": z["train_chunk_clip"],
                          "test_chunk_X": pick(z["test_chunk_X"]), "test_chunk_clip": z["test_chunk_clip"],
                          "test_durations_s": z["test_durations_s"]}
                streaming[m] = arm_streaming(tr_X, tr_names, stream, names[m], k)
                if "chunk_embed_ms_mean" in z.files:
                    streaming[m]["chunk_embed_ms_mean"] = round(float(z["chunk_embed_ms_mean"]), 3)
            print(inp, m, {a: per[a][m] for a in ARMS}, flush=True)
        out[inp] = summarize(per, scores, names, machines, n_boot)
        out[inp]["layer_selection"] = layers
        out[inp]["streaming"] = streaming
    if not out:
        raise FileNotFoundError(f"no fullband/ or notched/ embedding folders under {emb_dir}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/dcase2023"))
    ap.add_argument("--machines", nargs="+", default=["fan", "valve", "bearing"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--embeddings", type=Path, default=None)
    ap.add_argument("--layer", type=int, default=None, help="fixed layer instead of the source-only scan")
    ap.add_argument("--streaming-machines", nargs="*", default=["valve"])
    ap.add_argument("--streaming-window-s", type=float, default=2.0)
    ap.add_argument("--streaming-hop-s", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=Path("results/dcase2023_domain_knn.json"))
    args = ap.parse_args(argv)
    t0 = time.time()
    try:
        with threadpool_limits(limits=1):
            if args.embeddings is not None:
                res = {"features": "embeddings", "embeddings": str(args.embeddings),
                       **run_embeddings(args.embeddings, args.machines, args.bootstrap, args.k, args.layer)}
            else:
                res = {"features": "logmel_mean_std",
                       **run_logmel(args.data, args.machines, args.bootstrap, args.k, args.streaming_machines,
                                    args.streaming_window_s, args.streaming_hop_s)}
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    out = {"issue": 44, "dataset": "DCASE 2023 Task 2 dev (Zenodo 7882613, CC BY 4.0)", "k": args.k,
           "bootstrap_samples": args.bootstrap, "committed_baselines": COMMITTED_BASELINES,
           **res, "elapsed_s": round(time.time() - t0, 1)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({mode: {arm: (v["hmean"], v["hmean_bootstrap_95_ci"]) for arm, v in blk.items() if arm in ARMS}
                      for mode, blk in out.items() if isinstance(blk, dict) and "pooled" in blk}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
