"""Cache frozen-encoder clip embeddings for DCASE 2023 machines (#44, week 2).

Writes ``OUT/<input>/<machine>.npz`` for ``input`` in ``fullband`` and
``notched`` (300-3400 Hz pre-encoder notch) with:

* ``train_X`` / ``test_X``: ``(n_clips, n_layers, dim)`` mean-pooled layer outputs;
* ``train_names`` / ``test_names``: DCASE file names (domain and label live there);
* ``test_durations_s``;
* with ``--chunk-machines``, also ``train_chunk_X``, ``train_chunk_clip``,
  ``test_chunk_X``, ``test_chunk_clip`` for ``--chunk-window-s`` windows
  (``--chunk-hop-s`` hop), plus the median per-chunk embedding latency.

``--encoder beats`` needs ``torch``, a local checkpoint (``--checkpoint``,
e.g. ``BEATs_iter3_AS2M.pt``) and the upstream ``BEATs.py`` on ``PYTHONPATH``;
it is meant for a GPU node (``--device cuda``). ``--encoder logmel_stats``
runs the same pipeline on CPU with no downloads.

Usage::

    python scripts/extract_beats_embeddings.py --encoder beats \\
        --checkpoint ckpt/BEATs_iter3_AS2M.pt --device cuda \\
        --data data/dcase2023 --machines fan valve bearing \\
        --chunk-machines valve --out data/embeddings/beats_iter3
    python scripts/benchmark_domain_knn.py --embeddings data/embeddings/beats_iter3 \\
        --out results/dcase2023_beats_domain_knn.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acoustic.embedding_knn import ENCODERS, extract_embeddings  # noqa: E402
from acoustic.evaluate import _validate_machine_dirs  # noqa: E402
from acoustic.features import SR, load_wav, slice_wav_chunks  # noqa: E402


def _chunks(wavs: Sequence[np.ndarray], window_s: float, hop_s: float):
    rows: List[np.ndarray] = []
    clip: List[int] = []
    for i, w in enumerate(wavs):
        for ch in slice_wav_chunks(w, window_s, hop_s, sr=SR):
            rows.append(ch)
            clip.append(i)
    return rows, np.asarray(clip, dtype=np.int64)


def extract_machine(encoder, data: Path, machine: str, *, drop: bool, chunk_window_s: float | None,
                    chunk_hop_s: float) -> Dict[str, np.ndarray]:
    train, test = _validate_machine_dirs(data, machine)
    tr_w = [load_wav(p) for p in train]
    te_w = [load_wav(p) for p in test]
    out: Dict[str, np.ndarray] = {
        "train_X": extract_embeddings(encoder, tr_w, drop_speech_band=drop),
        "train_names": np.asarray([p.name for p in train]),
        "test_X": extract_embeddings(encoder, te_w, drop_speech_band=drop),
        "test_names": np.asarray([p.name for p in test]),
        "test_durations_s": np.asarray([w.size / SR for w in te_w], dtype=np.float64),
    }
    if chunk_window_s is not None:
        tr_c, tr_ci = _chunks(tr_w, chunk_window_s, chunk_hop_s)
        te_c, te_ci = _chunks(te_w, chunk_window_s, chunk_hop_s)
        out["train_chunk_X"] = extract_embeddings(encoder, tr_c, drop_speech_band=drop)
        out["train_chunk_clip"] = tr_ci
        t0 = time.perf_counter()
        out["test_chunk_X"] = extract_embeddings(encoder, te_c, drop_speech_band=drop)
        out["chunk_embed_ms_mean"] = np.asarray(1000.0 * (time.perf_counter() - t0) / max(1, len(te_c)))
        out["test_chunk_clip"] = te_ci
        out["chunk_window_s"] = np.asarray(chunk_window_s)
        out["chunk_hop_s"] = np.asarray(chunk_hop_s)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--encoder", choices=list(ENCODERS), default="beats")
    ap.add_argument("--checkpoint", type=Path, default=None, help="local BEATs .pt checkpoint")
    ap.add_argument("--beats-module", default="BEATs")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--data", type=Path, default=Path("data/dcase2023"))
    ap.add_argument("--machines", nargs="+", default=["fan", "valve", "bearing"])
    ap.add_argument("--inputs", nargs="+", choices=["fullband", "notched"], default=["fullband", "notched"])
    ap.add_argument("--chunk-machines", nargs="*", default=[])
    ap.add_argument("--chunk-window-s", type=float, default=2.0)
    ap.add_argument("--chunk-hop-s", type=float, default=1.0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    if args.encoder == "beats":
        if args.checkpoint is None:
            ap.error("--encoder beats needs --checkpoint")
        encoder = ENCODERS["beats"](args.checkpoint, module=args.beats_module, device=args.device)
    else:
        encoder = ENCODERS[args.encoder]()
    meta = {"encoder": args.encoder, "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "n_layers": int(encoder.n_layers), "pooling": "mean over time", "files": []}
    for inp in args.inputs:
        (args.out / inp).mkdir(parents=True, exist_ok=True)
        for m in args.machines:
            t0 = time.perf_counter()
            arrays = extract_machine(encoder, args.data, m, drop=(inp == "notched"),
                                     chunk_window_s=args.chunk_window_s if m in args.chunk_machines else None,
                                     chunk_hop_s=args.chunk_hop_s)
            path = args.out / inp / f"{m}.npz"
            np.savez_compressed(path, **arrays)
            meta["files"].append({"path": str(path), "input": inp, "machine": m,
                                  "train_shape": list(arrays["train_X"].shape),
                                  "elapsed_s": round(time.perf_counter() - t0, 1)})
            print(json.dumps(meta["files"][-1]), flush=True)
    (args.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
