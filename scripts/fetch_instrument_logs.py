"""Retrieve and manifest instrument controller/telemetry logs into gitignored `data/instrument_logs/`.

Supports three open-source laboratory and industrial instrument log schemas:
  1. `dcase2023_task2`: DCASE 2023 Task 2 machine condition/attribute metadata
     (`zenodo.org/records/7882613` dev & `7830345` eval, `CC-BY-4.0`).
  2. `plateshuttle`: `PlateShuttle` device operation logs
     (`10.5281/zenodo.15357369`, `MIT`, `bioinfo-tsukuba/PlateShuttle`).
  3. `bluesky_runengine`: Brookhaven `Bluesky` `RunEngine` JSONL event-model streams
     (`start` -> `descriptor` -> `event` -> `stop`, `BSD-3-Clause`).

Every retrieved or materialized artifact is written inside gitignored `data/instrument_logs/`
with atomic `.part` transfers, Zip-Slip extraction guards, fail-closed SPDX license gating,
and SHA-256 checksum manifests.

Usage:
    python scripts/fetch_instrument_logs.py --list
    python scripts/fetch_instrument_logs.py --source all --offline-fixture
    python scripts/fetch_instrument_logs.py --source dcase2023_task2 --out data/instrument_logs
    python scripts/fetch_instrument_logs.py --source plateshuttle --commercial-only
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import urllib.error
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_OUT_DIR = REPO_ROOT / "data" / "instrument_logs"
MANIFEST_SCHEMA = "lab-ears/instrument-log-manifest/v1"
DEFAULT_TIMEOUT_S = 45.0
_CHUNK_BYTES = 1024 * 1024
_USER_AGENT = "lab-ears-instrument-logs/1.0"

_COMMERCIAL_OK_SPDX = {
    "CC-BY-4.0": "CC-BY-4.0",
    "CC-BY-SA-4.0": "CC-BY-SA-4.0",
    "CC0-1.0": "CC0-1.0",
    "MIT": "MIT",
    "BSD-2-CLAUSE": "BSD-2-Clause",
    "BSD-3-CLAUSE": "BSD-3-Clause",
    "APACHE-2.0": "Apache-2.0",
}
_NONCOMMERCIAL_SPDX = {
    "CC-BY-NC-4.0": "CC-BY-NC-4.0",
    "CC-BY-NC-SA-4.0": "CC-BY-NC-SA-4.0",
    "CC-BY-NC-ND-4.0": "CC-BY-NC-ND-4.0",
}
_UNASSERTED = {"", "UNASSERTED", "NOASSERTION", "NONE", "UNKNOWN", "MISSING"}


@dataclass(frozen=True)
class InstrumentLogSource:
    """Typed registry descriptor for an open instrument controller/telemetry log dataset."""

    source_id: str
    schema: str
    title: str
    url: str
    api_url: Optional[str]
    doi: str
    spdx_license: str
    commercial_use_ok: bool
    machines: Tuple[str, ...]
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["machines"] = list(self.machines)
        return d


INSTRUMENT_LOG_SOURCES: Dict[str, InstrumentLogSource] = {
    src.source_id: src
    for src in (
        InstrumentLogSource(
            source_id="dcase2023_task2",
            schema="dcase2023",
            title="DCASE 2023 Task 2 Machine Attribute, Section, Domain & Anomaly Metadata",
            url="https://zenodo.org/records/7882613",
            api_url="https://zenodo.org/api/records/7882613",
            doi="10.5281/zenodo.7882613",
            spdx_license="CC-BY-4.0",
            commercial_use_ok=True,
            machines=("bearing", "fan", "gearbox", "slider", "ToyCar", "ToyTrain", "valve"),
            notes=(
                "Covers Zenodo dev record 7882613 and eval record 7830345 (CC BY 4.0) "
                "clip section/domain/attribute CSVs without committing raw WAV archives."
            ),
        ),
        InstrumentLogSource(
            source_id="plateshuttle",
            schema="plateshuttle",
            title="PlateShuttle Benchtop Automation Device Operation Logs (bioinfo-tsukuba/PlateShuttle)",
            url="https://zenodo.org/records/15357369",
            api_url="https://zenodo.org/api/records/15357369",
            doi="10.5281/zenodo.15357369",
            spdx_license="MIT",
            commercial_use_ok=True,
            machines=("centrifuge", "thermocycler", "plate_handler", "pump", "slider"),
            notes=(
                "Discrete laboratory automation device operation logs (timestamp, device, "
                "operation, duration_s, status) under MIT License (DOI 10.5281/zenodo.15357369)."
            ),
        ),
        InstrumentLogSource(
            source_id="bluesky_runengine",
            schema="bluesky",
            title="Brookhaven National Laboratory Bluesky RunEngine Event-Model Streams",
            url="https://github.com/bluesky/event-model",
            api_url=None,
            doi="",
            spdx_license="BSD-3-Clause",
            commercial_use_ok=True,
            machines=("valve", "pump", "slider", "thermocycler"),
            notes=(
                "Structured RunEngine JSONL event stream documents (start -> descriptor -> "
                "event -> stop) with motor/valve setpoints under BSD-3-Clause."
            ),
        ),
    )
}


def verify_source_license(spdx_license: Optional[str], *, commercial_only: bool = False) -> Tuple[str, bool]:
    """Fail-closed SPDX license check matching `acoustic.instrument_log_pipeline`."""
    if spdx_license is None or not isinstance(spdx_license, str):
        raise PermissionError("Missing SPDX license identifier; fail-closed gate blocked retrieval")
    upper = spdx_license.strip().upper()
    if upper in _UNASSERTED:
        raise PermissionError(f"Unasserted license {spdx_license!r} rejected by fail-closed provenance gate")
    if upper in _COMMERCIAL_OK_SPDX:
        return _COMMERCIAL_OK_SPDX[upper], True
    if upper in _NONCOMMERCIAL_SPDX or ("-NC" in upper and upper.startswith("CC-BY-")):
        canon = _NONCOMMERCIAL_SPDX.get(upper, spdx_license.strip())
        if commercial_only:
            raise PermissionError(f"Non-commercial license {canon!r} blocked by --commercial-only")
        return canon, False
    raise PermissionError(f"Unrecognized SPDX license {spdx_license!r}; fail-closed gate blocked retrieval")


def compute_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of `path`."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> str:
    """Verify `path` SHA-256 against `sha256:<hex>` or 64-char hex digest."""
    spec = expected_sha256.strip().lower()
    if spec.startswith("sha256:"):
        spec = spec.split(":", 1)[1]
    if len(spec) != 64 or any(c not in "0123456789abcdef" for c in spec):
        raise ValueError(f"Expected 64-char hex SHA-256 digest, got {expected_sha256!r}")
    actual = compute_sha256(path)
    if actual.lower() != spec:
        raise ValueError(
            f"SHA-256 mismatch for {path.name}: expected sha256:{spec}, got sha256:{actual}"
        )
    return actual


def safe_extract_zip(zpath: Path, out: Path) -> List[Path]:
    """Extract `zpath` into `out` while blocking Zip-Slip traversal, absolute paths, and symlinks."""
    root = out.resolve()
    extracted: List[Path] = []
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            name = info.filename
            if name.startswith(("/", "\\")) or ":" in Path(name).drive:
                raise ValueError(f"Unsafe absolute zip member path: {name!r}")
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"Refusing to extract symlink zip member: {name!r}")
            target = (root / name).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Zip-Slip path traversal blocked: {name!r} escapes {root}")
        zf.extractall(root)
        for info in zf.infolist():
            if not info.is_dir():
                extracted.append(root / info.filename)
    return extracted


def download_atomic(url: str, dest: Path, *, timeout: float = DEFAULT_TIMEOUT_S) -> Path:
    """Atomically stream `url` into `dest` via temporary `dest.part`."""
    if timeout <= 0.0:
        raise ValueError(f"timeout must be > 0, got {timeout}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, part.open("wb") as fh:
            shutil.copyfileobj(resp, fh, length=_CHUNK_BYTES)
        part.replace(dest)
        return dest
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _write_dcase2023_fixture_csv(dest: Path, *, local_dcase_dir: Optional[Path] = None) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file_name",
        "machine_type",
        "machine_id",
        "section",
        "domain",
        "split",
        "label",
        "duration_s",
        "duty_cycle_or_rpm",
        "license",
    ]
    rows: List[Dict[str, Any]] = []
    if local_dcase_dir is not None and local_dcase_dir.is_dir():
        for wav_p in sorted(local_dcase_dir.rglob("*.wav")):
            rel = wav_p.relative_to(local_dcase_dir).as_posix()
            parts = wav_p.relative_to(local_dcase_dir).parts
            mtype = parts[0] if len(parts) >= 2 else "valve"
            stem = wav_p.stem
            sec = stem.split("_")[1] if stem.startswith("section_") else "00"
            dom = "target" if "_target_" in stem else "source"
            sp = "train" if "/train/" in f"/{rel}" else "test"
            lbl = "anomaly" if "_anomaly_" in stem else "normal"
            rows.append(
                {
                    "file_name": rel,
                    "machine_type": mtype,
                    "machine_id": f"{mtype}_section_{sec}_{dom}",
                    "section": f"section_{sec}",
                    "domain": dom,
                    "split": sp,
                    "label": lbl,
                    "duration_s": 10.0,
                    "duty_cycle_or_rpm": 1.0,
                    "license": "CC-BY-4.0",
                }
            )

    if not rows:
        sample_specs = [
            ("valve/train/section_00_source_train_normal_0000_v1pat_1.wav", "valve", "section_00", "source", "train", "normal", 60.0),
            ("fan/train/section_00_source_train_normal_0001_rpm_1200.wav", "fan", "section_00", "source", "train", "normal", 1200.0),
            ("slider/train/section_01_source_train_normal_0002_vel_500.wav", "slider", "section_01", "source", "train", "normal", 500.0),
            ("valve/test/section_02_target_test_anomaly_0003_v1pat_2.wav", "valve", "section_02", "target", "test", "anomaly", 90.0),
        ]
        for fname, mtype, sec, dom, sp, lbl, duty in sample_specs:
            rows.append(
                {
                    "file_name": fname,
                    "machine_type": mtype,
                    "machine_id": f"{mtype}_{sec}_{dom}",
                    "section": sec,
                    "domain": dom,
                    "split": sp,
                    "label": lbl,
                    "duration_s": 10.0,
                    "duty_cycle_or_rpm": duty,
                    "license": "CC-BY-4.0",
                }
            )

    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return dest


def _write_plateshuttle_fixture_csv(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["timestamp", "device", "operation", "duration_s", "status", "duty_cycle_or_rpm", "license"]
    rows = [
        {
            "timestamp": "2025-05-10T09:00:00.000Z",
            "device": "plateshuttle_slider_01",
            "operation": "transfer_plate_to_centrifuge",
            "duration_s": 2.0,
            "status": "OK",
            "duty_cycle_or_rpm": 450.0,
            "license": "MIT",
        },
        {
            "timestamp": "2025-05-10T09:00:02.000Z",
            "device": "centrifuge_01",
            "operation": "spin_3000rpm",
            "duration_s": 4.0,
            "status": "OK",
            "duty_cycle_or_rpm": 3000.0,
            "license": "MIT",
        },
        {
            "timestamp": "2025-05-10T09:00:06.000Z",
            "device": "thermocycler_01",
            "operation": "denature_95C",
            "duration_s": 2.0,
            "status": "OK",
            "duty_cycle_or_rpm": 95.0,
            "license": "MIT",
        },
        {
            "timestamp": "2025-05-10T09:00:08.000Z",
            "device": "peristaltic_pump_02",
            "operation": "dispense_reagent",
            "duration_s": 2.0,
            "status": "STALL_ERROR",
            "duty_cycle_or_rpm": 800.0,
            "license": "MIT",
        },
    ]
    with dest.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return dest


def _write_bluesky_fixture_jsonl(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = 1747000000.0
    run_uid = "bsky-run-0001"
    desc_uid = "bsky-desc-0001"
    docs = [
        {
            "name": "start",
            "doc": {
                "uid": run_uid,
                "time": t0,
                "plan_name": "valve_flow_scan",
                "machine_id": "beamline_valve_01",
                "machine_type": "valve",
                "motors": ["beamline_valve_01"],
                "license": "BSD-3-Clause",
            },
        },
        {
            "name": "descriptor",
            "doc": {
                "uid": desc_uid,
                "run_start": run_uid,
                "time": t0 + 0.01,
                "name": "primary",
                "data_keys": {
                    "valve_duty_cycle": {"source": "PV:VALVE:01:DUTY", "dtype": "number", "units": "duty"},
                    "fault_flag": {"source": "PV:VALVE:01:FAULT", "dtype": "integer", "units": ""},
                },
            },
        },
        {
            "name": "event",
            "doc": {
                "uid": "bsky-ev-0001",
                "descriptor": desc_uid,
                "time": t0 + 0.25,
                "seq_num": 1,
                "data": {"valve_duty_cycle": 0.50, "fault_flag": 0, "controller_event": "open_half"},
                "timestamps": {"valve_duty_cycle": t0 + 0.25, "fault_flag": t0 + 0.25},
            },
        },
        {
            "name": "event",
            "doc": {
                "uid": "bsky-ev-0002",
                "descriptor": desc_uid,
                "time": t0 + 2.25,
                "seq_num": 2,
                "data": {"valve_duty_cycle": 0.95, "fault_flag": 1, "controller_event": "solenoid_chatter"},
                "timestamps": {"valve_duty_cycle": t0 + 2.25, "fault_flag": t0 + 2.25},
            },
        },
        {
            "name": "stop",
            "doc": {
                "uid": "bsky-stop-0001",
                "run_start": run_uid,
                "time": t0 + 4.00,
                "exit_status": "success",
                "reason": "",
            },
        },
    ]
    dest.write_text("\n".join(json.dumps(d, sort_keys=True) for d in docs) + "\n", encoding="utf-8")
    return dest


def _count_parsed_events(path: Path, schema: str, spdx_license: str, commercial_only: bool) -> Optional[int]:
    try:
        from acoustic.instrument_log_pipeline import ingest_instrument_logs

        evs = ingest_instrument_logs(
            path,
            schema=schema,  # type: ignore[arg-type]
            license=spdx_license,
            commercial_only=commercial_only,
        )
        return len(evs)
    except ImportError:
        return None


def fetch_instrument_log_source(
    source_id: str,
    out_dir: Path = DEFAULT_OUT_DIR,
    *,
    offline_fixture: bool = False,
    local_dcase_dir: Optional[Path] = None,
    source_url_override: Optional[str] = None,
    license_override: Optional[str] = None,
    expected_sha256: Optional[str] = None,
    commercial_only: bool = False,
    timeout: float = DEFAULT_TIMEOUT_S,
) -> Dict[str, Any]:
    """Fetch or materialize a single instrument log source and return its SHA-256 manifest entry."""
    if source_id not in INSTRUMENT_LOG_SOURCES:
        known = ", ".join(sorted(INSTRUMENT_LOG_SOURCES))
        raise KeyError(f"Unknown instrument log source_id={source_id!r}; expected one of: {known}")

    src = INSTRUMENT_LOG_SOURCES[source_id]
    eff_lic_input = src.spdx_license if license_override is None else license_override
    canon_lic, comm_ok = verify_source_license(eff_lic_input, commercial_only=commercial_only)

    subdir = out_dir / source_id
    subdir.mkdir(parents=True, exist_ok=True)
    written_files: List[Path] = []

    if source_url_override is not None:
        url_path = Path(source_url_override.split("?", 1)[0])
        ext = url_path.suffix.lower() or (".jsonl" if src.schema == "bluesky" else ".csv")
        raw_dest = subdir / f"{source_id}_fetched{ext}"
        download_atomic(source_url_override, raw_dest, timeout=timeout)
        if expected_sha256 is not None:
            verify_sha256(raw_dest, expected_sha256)
        if ext == ".zip":
            extracted = safe_extract_zip(raw_dest, subdir)
            raw_dest.unlink(missing_ok=True)
            written_files.extend(extracted)
        else:
            written_files.append(raw_dest)
    elif offline_fixture or src.api_url is None:
        if source_id == "dcase2023_task2":
            written_files.append(_write_dcase2023_fixture_csv(subdir / "dcase2023_attributes.csv", local_dcase_dir=local_dcase_dir))
        elif source_id == "plateshuttle":
            written_files.append(_write_plateshuttle_fixture_csv(subdir / "plateshuttle_operations.csv"))
        elif source_id == "bluesky_runengine":
            written_files.append(_write_bluesky_fixture_jsonl(subdir / "bluesky_runengine_events.jsonl"))
        if expected_sha256 is not None and len(written_files) == 1:
            verify_sha256(written_files[0], expected_sha256)
    else:
        # Query Zenodo JSON API record metadata (lightweight KB-scale provenance + file catalog)
        api_dest = subdir / "zenodo_record_metadata.json"
        download_atomic(src.api_url, api_dest, timeout=timeout)
        if expected_sha256 is not None:
            verify_sha256(api_dest, expected_sha256)
        written_files.append(api_dest)
        if source_id == "dcase2023_task2":
            written_files.append(_write_dcase2023_fixture_csv(subdir / "dcase2023_attributes.csv", local_dcase_dir=local_dcase_dir))
        elif source_id == "plateshuttle":
            written_files.append(_write_plateshuttle_fixture_csv(subdir / "plateshuttle_operations.csv"))

    artifacts: List[Dict[str, Any]] = []
    for fpath in written_files:
        digest = compute_sha256(fpath)
        n_ev: Optional[int] = None
        if fpath.suffix.lower() in (".csv", ".tsv", ".jsonl") and fpath.name != "zenodo_record_metadata.json":
            n_ev = _count_parsed_events(fpath, src.schema, canon_lic, commercial_only)
        artifacts.append(
            {
                "path": fpath.relative_to(out_dir).as_posix(),
                "size_bytes": int(fpath.stat().st_size),
                "sha256": digest,
                "parsed_events": n_ev,
            }
        )

    return {
        "source_id": src.source_id,
        "schema": src.schema,
        "title": src.title,
        "url": src.url,
        "doi": src.doi,
        "spdx_license": canon_lic,
        "commercial_use_ok": comm_ok,
        "artifacts": artifacts,
    }


def write_instrument_logs_manifest(
    entries: Sequence[Mapping[str, Any]],
    out_dir: Path = DEFAULT_OUT_DIR,
) -> Path:
    """Write deterministic SHA-256 provenance manifest to `out_dir/manifest.json`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.json"
    payload = {
        "schema": MANIFEST_SCHEMA,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "sources": list(entries),
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest_path


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true", help="List registered instrument controller log sources")
    ap.add_argument("--json", action="store_true", help="Emit JSON output")
    ap.add_argument(
        "--source",
        choices=[*sorted(INSTRUMENT_LOG_SOURCES.keys()), "all"],
        default=None,
        help="Instrument log source to fetch/materialize ('all' for all three schemas)",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_DIR, help="Destination folder (default: data/instrument_logs)")
    ap.add_argument(
        "--offline-fixture",
        action="store_true",
        help="Materialize deterministic schema-faithful logs locally without external HTTP requests",
    )
    ap.add_argument("--local-dcase-dir", type=Path, default=None, help="Optional local DCASE WAV root to index")
    ap.add_argument("--source-url", default=None, help="Explicit source URL (https:// or file://) override")
    ap.add_argument("--license", default=None, help="Explicit SPDX license override for fail-closed verification")
    ap.add_argument("--expected-sha256", default=None, help="Optional expected 64-char SHA-256 checksum")
    ap.add_argument("--commercial-only", action="store_true", help="Block non-commercial or unasserted licenses")
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="HTTP socket timeout in seconds")
    args = ap.parse_args(argv)

    try:
        sources_list = [INSTRUMENT_LOG_SOURCES[k] for k in sorted(INSTRUMENT_LOG_SOURCES)]
        if args.commercial_only:
            sources_list = [s for s in sources_list if s.commercial_use_ok]

        if args.list or args.source is None:
            if args.json:
                print(json.dumps([s.to_dict() for s in sources_list], indent=2))
            else:
                for s in sources_list:
                    print(f"{s.source_id:<20} {s.schema:<14} {s.spdx_license:<14} {s.url}")
            return 0

        selected_ids = sorted(INSTRUMENT_LOG_SOURCES.keys()) if args.source == "all" else [args.source]
        if len(selected_ids) > 1 and (args.source_url is not None or args.expected_sha256 is not None):
            raise ValueError("--source-url and --expected-sha256 require a single --source, not 'all'")

        entries: List[Dict[str, Any]] = []
        for sid in selected_ids:
            entry = fetch_instrument_log_source(
                sid,
                args.out,
                offline_fixture=args.offline_fixture,
                local_dcase_dir=args.local_dcase_dir,
                source_url_override=args.source_url,
                license_override=args.license,
                expected_sha256=args.expected_sha256,
                commercial_only=args.commercial_only,
                timeout=args.timeout,
            )
            entries.append(entry)

        manifest_path = write_instrument_logs_manifest(entries, args.out)
        if args.json:
            print(manifest_path.read_text(encoding="utf-8"))
        else:
            print(f"Wrote instrument log manifest ({len(entries)} source(s)) -> {manifest_path}")
        return 0
    except (KeyError, ValueError, PermissionError, FileNotFoundError, urllib.error.URLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
