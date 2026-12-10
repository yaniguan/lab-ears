"""Instrument Controller Event-to-Acoustic Alignment Pipeline (`lab-ears`, Layer L2).

Ingests discrete instrument controller and telemetry logs across three open laboratory
and industrial schemas:
  1. DCASE 2023 Task 2 (`zenodo.org/records/7882613` / `7830345`, `CC-BY-4.0`) machine
     attribute/section/domain/anomaly metadata CSVs and clip filenames.
  2. Brookhaven `Bluesky` `RunEngine` (`BSD-3-Clause`) JSONL event-model document streams
     (`start` -> `descriptor` -> `event` -> `stop` timestamps and motor/valve setpoints).
  3. `PlateShuttle` (`10.5281/zenodo.15357369`, `MIT`, `bioinfo-tsukuba/PlateShuttle`)
     device operation logs (`timestamp`, `device`, `operation`, `duration_s`, `status`).

Enforces:
  - Fail-closed Provenance & License Gate (`verify_provenance_license`, `LicenseGateError`).
  - Strictly causal streaming acoustic window alignment (`window_s=2.0`, `hop_s=0.5`,
    `sample_rate_hz=16000`) with zero future lookahead beyond `window_end_s`.
  - Privacy-first `VoiceRedactionGate` (`mode="drop"` or `mode="mask"`) with explicit VAD
    intervals, controller `speech_detected` flags, and spectral voice-band energy +
    glottal harmonicity fallback enforced BEFORE acoustic feature extraction.
  - Regime-conditioned log-mel feature extraction (`acoustic/features.py`) with zero
    raw-audio retention (`raw_audio_kept=False`) and `machine_id`-disjoint train/val/test
    splitting (`split_by_machine_id`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Literal,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
)

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .features import (
    N_FFT,
    SPEECH_BAND_HZ,
    SR,
    clip_vector,
    load_wav_info,
    log_mel,
    retained_mel_bands_hz,
)
from .open_datasets import parse_dcase_filename

PIPELINE_SCHEMA = "lab-ears/instrument-log-pipeline/v1"

CANONICAL_MACHINE_TYPES: Tuple[str, ...] = (
    "valve",
    "pump",
    "centrifuge",
    "thermocycler",
    "fan",
    "slider",
    "bearing",
    "gearbox",
    "plate_handler",
    "other",
)
_MACHINE_TYPE_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(CANONICAL_MACHINE_TYPES)}

COMMERCIAL_OK_SPDX: Dict[str, str] = {
    "CC-BY-4.0": "CC-BY-4.0",
    "CC-BY-SA-4.0": "CC-BY-SA-4.0",
    "CC0-1.0": "CC0-1.0",
    "MIT": "MIT",
    "BSD-2-CLAUSE": "BSD-2-Clause",
    "BSD-3-CLAUSE": "BSD-3-Clause",
    "APACHE-2.0": "Apache-2.0",
    "ISC": "ISC",
    "0BSD": "0BSD",
    "UNLICENSE": "Unlicense",
}

NONCOMMERCIAL_SPDX: Dict[str, str] = {
    "CC-BY-NC-4.0": "CC-BY-NC-4.0",
    "CC-BY-NC-SA-4.0": "CC-BY-NC-SA-4.0",
    "CC-BY-NC-ND-4.0": "CC-BY-NC-ND-4.0",
    "CC-BY-ND-4.0": "CC-BY-ND-4.0",
    "LICENSEREF-TOYADMOS2-NC": "LicenseRef-ToyADMOS2-NC",
}

_UNASSERTED_TOKENS = frozenset(
    {
        "",
        "UNASSERTED",
        "NOASSERTION",
        "NONE",
        "UNKNOWN",
        "MISSING",
        "NULL",
        "N/A",
        "CUSTOM",
        "PROPRIETARY",
    }
)

_FAULT_STATUS_TOKENS = frozenset(
    {
        "error",
        "fault",
        "fail",
        "failed",
        "failure",
        "timeout",
        "stall",
        "stalled",
        "jam",
        "jammed",
        "abort",
        "aborted",
        "anomaly",
        "abnormal",
        "alarm",
        "overcurrent",
        "cavitation",
    }
)

_NORMAL_STATUS_TOKENS = frozenset(
    {
        "ok",
        "success",
        "succeeded",
        "completed",
        "complete",
        "normal",
        "ready",
        "running",
        "done",
        "pass",
        "passed",
        "idle",
    }
)

_RPM_OR_DUTY_KEY_RE = re.compile(
    r"(?:duty_cycle_or_rpm|duty_cycle|duty|rpm|speed|vel|velocity|setpoint|flow_rate|freq_hz|pwm)",
    re.IGNORECASE,
)
_EMBEDDED_RPM_RE = re.compile(r"(?P<val>\d+(?:\.\d+)?)\s*(?P<unit>rpm|%|pct|hz)", re.IGNORECASE)

RedactionMode = Literal["drop", "mask"]
LogSchema = Literal["auto", "dcase2023", "bluesky", "plateshuttle", "canonical"]
TItem = TypeVar("TItem")


class LicenseGateError(PermissionError, ValueError):
    """Raised when provenance or SPDX license checks fail closed."""


def verify_provenance_license(
    license_id: Optional[str],
    *,
    commercial_only: bool = False,
) -> Tuple[str, bool]:
    """Fail-closed SPDX provenance and commercial-use license gate.

    Rejects missing/`UNASSERTED`/`NOASSERTION`/unrecognized licenses unconditionally,
    and blocks non-commercial (`-NC` / `ND`) licenses whenever `commercial_only=True`.
    Returns `(canonical_spdx_id, commercial_use_ok)`.
    """
    if license_id is None or not isinstance(license_id, str):
        raise LicenseGateError("Missing dataset/event license: fail-closed provenance gate requires explicit SPDX ID")

    cleaned = license_id.strip()
    upper = cleaned.upper()
    if upper in _UNASSERTED_TOKENS:
        raise LicenseGateError(
            f"Rejected unasserted or missing license {license_id!r}; explicit SPDX license is required"
        )

    if upper in COMMERCIAL_OK_SPDX:
        return COMMERCIAL_OK_SPDX[upper], True

    if upper in NONCOMMERCIAL_SPDX:
        canon = NONCOMMERCIAL_SPDX[upper]
        if commercial_only:
            raise LicenseGateError(
                f"Non-commercial license {canon!r} blocked by commercial_only=True provenance gate"
            )
        return canon, False

    if (upper.startswith("CC-BY-") and ("-NC" in upper or "-ND" in upper)) or (
        upper.startswith("LICENSEREF-") and upper.endswith("-NC")
    ):
        if commercial_only:
            raise LicenseGateError(
                f"Non-commercial license {cleaned!r} blocked by commercial_only=True provenance gate"
            )
        return cleaned, False

    raise LicenseGateError(
        f"Unrecognized or unverified SPDX license {license_id!r}; register a verified SPDX identifier"
    )


def normalize_machine_type(raw_type: Optional[str], *, fallback_hint: str = "") -> str:
    """Normalize diverse instrument/device names onto `CANONICAL_MACHINE_TYPES`."""
    probe = f"{raw_type or ''} {fallback_hint}".strip().lower()
    if not probe:
        return "other"

    toks = [t for t in re.split(r"[^a-z0-9]+", probe) if t]
    for exact in toks:
        if exact in _MACHINE_TYPE_INDEX and exact != "other":
            return exact

    keyword_map: Tuple[Tuple[Tuple[str, ...], str], ...] = (
        (("plateshuttle", "plate_shuttle", "shuttle", "handler", "gripper", "grip_plate", "robot", "conveyor", "toycar", "toytrain"), "plate_handler"),
        (("valve", "solenoid", "pinch", "shutter"), "valve"),
        (("pump", "peristaltic", "syringe", "dispens", "aspirat", "pipet"), "pump"),
        (("centrifug", "spin", "rotor"), "centrifuge"),
        (("thermocycler", "pcr", "cycler", "peltier", "heater"), "thermocycler"),
        (("fan", "blower", "cooling", "ventilat", "incubat"), "fan"),
        (("slider", "rail", "linear", "stage", "gantry", "axis"), "slider"),
        (("bearing", "spindle"), "bearing"),
        (("gearbox", "gear", "transmission"), "gearbox"),
    )
    for prefixes, canonical in keyword_map:
        if any(p in probe for p in prefixes):
            return canonical
    return "other"


def machine_type_one_hot(machine_type: str) -> np.ndarray:
    """Return deterministic float32 one-hot vector of length `len(CANONICAL_MACHINE_TYPES)`."""
    norm = normalize_machine_type(machine_type)
    vec = np.zeros(len(CANONICAL_MACHINE_TYPES), dtype=np.float32)
    vec[_MACHINE_TYPE_INDEX[norm]] = 1.0
    return vec


def _is_real_number(val: object) -> bool:
    return isinstance(val, (int, float, np.number)) and not isinstance(val, bool)


def _parse_bool_flag(val: object) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, np.integer)):
        return int(val) != 0
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Boolean flag cannot be NaN/Inf: {val!r}")
        return val != 0.0
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("1", "true", "yes", "y", "fault", "anomaly", "abnormal", "error", "fail", "failed"):
            return True
        if s in ("0", "false", "no", "n", "", "normal", "ok", "success", "none"):
            return False
    raise ValueError(f"Cannot parse boolean flag from {val!r}")


def _parse_vad_intervals(raw: object) -> Tuple[Tuple[float, float], ...]:
    if raw is None or raw == "" or raw == []:
        return ()
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return ()
        if text.startswith("["):
            parsed = json.loads(text)
            return _parse_vad_intervals(parsed)
        parts = [p.strip() for p in re.split(r"[;|,]", text) if p.strip()]
        intervals: List[Tuple[float, float]] = []
        for part in parts:
            if ":" in part:
                lo_s, hi_s = part.split(":", 1)
            elif "-" in part:
                lo_s, hi_s = part.split("-", 1)
            else:
                raise ValueError(f"Invalid VAD interval token {part!r}; expected 'start:end'")
            lo_f, hi_f = float(lo_s), float(hi_s)
            if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or lo_f < 0.0 or hi_f < lo_f:
                raise ValueError(f"Invalid VAD interval ({lo_f}, {hi_f})")
            if hi_f > lo_f:
                intervals.append((lo_f, hi_f))
        return tuple(intervals)

    if isinstance(raw, Iterable):
        out: List[Tuple[float, float]] = []
        for item in raw:
            if isinstance(item, Mapping):
                lo_f = float(item["start_s"])
                hi_f = float(item["end_s"])
            elif isinstance(item, (list, tuple)) and len(item) == 2:
                lo_f, hi_f = float(item[0]), float(item[1])
            else:
                raise ValueError(f"Invalid VAD interval entry {item!r}")
            if not (math.isfinite(lo_f) and math.isfinite(hi_f)) or lo_f < 0.0 or hi_f < lo_f:
                raise ValueError(f"Invalid VAD interval ({lo_f}, {hi_f})")
            if hi_f > lo_f:
                out.append((lo_f, hi_f))
        return tuple(out)

    raise ValueError(f"Unsupported vad_intervals value: {raw!r}")


def _parse_timestamp_value(raw: object) -> Tuple[float, bool]:
    """Parse float seconds or ISO-8601 string. Returns `(seconds, is_wallclock_epoch)`."""
    if _is_real_number(raw):
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"Non-finite timestamp: {raw!r}")
        return val, val >= 1e8
    if isinstance(raw, str):
        s = raw.strip()
        if not s:
            raise ValueError("Empty timestamp string")
        try:
            val = float(s)
            if not math.isfinite(val):
                raise ValueError(f"Non-finite timestamp: {raw!r}")
            return val, val >= 1e8
        except ValueError:
            iso = s[:-1] + "+00:00" if s.endswith("Z") else s
            dt = datetime.fromisoformat(iso)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return float(dt.timestamp()), True
    raise ValueError(f"Unsupported timestamp value: {raw!r}")


def _merge_intervals(intervals: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    valid = sorted((float(lo), float(hi)) for lo, hi in intervals if float(hi) > float(lo))
    if not valid:
        return []
    merged: List[Tuple[float, float]] = [valid[0]]
    for lo, hi in valid[1:]:
        prev_lo, prev_hi = merged[-1]
        if lo <= prev_hi + 1e-9:
            merged[-1] = (prev_lo, max(prev_hi, hi))
        else:
            merged.append((lo, hi))
    return merged


@dataclass(frozen=True)
class InstrumentControllerEvent:
    """Canonical discrete instrument controller or telemetry event."""

    timestamp_s: float
    machine_id: str
    machine_type: str
    controller_event: str
    duty_cycle_or_rpm: float = 0.0
    fault_flag: bool = False
    license: str = "UNASSERTED"
    duration_s: Optional[float] = None
    speech_detected: bool = False
    vad_intervals: Tuple[Tuple[float, float], ...] = ()
    domain: str = "source"
    fault_regime: Optional[str] = None
    source_schema: str = "canonical"
    clip_or_run_id: str = ""
    attributes: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _is_real_number(self.timestamp_s) or not math.isfinite(float(self.timestamp_s)):
            raise ValueError(f"timestamp_s must be finite, got {self.timestamp_s!r}")
        ts = float(self.timestamp_s)
        if ts < 0.0:
            raise ValueError(f"timestamp_s must be >= 0.0, got {ts}")
        object.__setattr__(self, "timestamp_s", ts)

        if self.duration_s is not None:
            if not _is_real_number(self.duration_s) or not math.isfinite(float(self.duration_s)):
                raise ValueError(f"duration_s must be finite or None, got {self.duration_s!r}")
            dur = float(self.duration_s)
            if dur < 0.0:
                raise ValueError(f"duration_s must be >= 0.0, got {dur}")
            object.__setattr__(self, "duration_s", dur)

        if not isinstance(self.machine_id, str) or not self.machine_id.strip():
            raise ValueError("machine_id must be a non-empty string")
        object.__setattr__(self, "machine_id", self.machine_id.strip())

        norm_mtype = normalize_machine_type(self.machine_type, fallback_hint=self.machine_id)
        object.__setattr__(self, "machine_type", norm_mtype)

        if not isinstance(self.controller_event, str) or not self.controller_event.strip():
            raise ValueError("controller_event must be a non-empty string")
        object.__setattr__(self, "controller_event", self.controller_event.strip())

        if not _is_real_number(self.duty_cycle_or_rpm) or not math.isfinite(float(self.duty_cycle_or_rpm)):
            raise ValueError(f"duty_cycle_or_rpm must be finite, got {self.duty_cycle_or_rpm!r}")
        object.__setattr__(self, "duty_cycle_or_rpm", float(self.duty_cycle_or_rpm))

        object.__setattr__(self, "fault_flag", bool(self.fault_flag))
        object.__setattr__(self, "speech_detected", bool(self.speech_detected))
        object.__setattr__(self, "vad_intervals", _parse_vad_intervals(self.vad_intervals))

        canon_lic, _ = verify_provenance_license(self.license, commercial_only=False)
        object.__setattr__(self, "license", canon_lic)

        dom = str(self.domain or "source").strip().lower()
        object.__setattr__(self, "domain", dom if dom else "source")

        if self.fault_regime is None:
            object.__setattr__(self, "fault_regime", "fault" if self.fault_flag else "normal")
        else:
            object.__setattr__(self, "fault_regime", str(self.fault_regime).strip() or "normal")

        object.__setattr__(self, "attributes", dict(self.attributes))

    @property
    def end_timestamp_s(self) -> float:
        if self.duration_s is not None and self.duration_s > 0.0:
            return self.timestamp_s + self.duration_s
        return self.timestamp_s

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["vad_intervals"] = [list(iv) for iv in self.vad_intervals]
        return d


def _extract_dcase_tail_attrs(filename: str) -> Dict[str, str]:
    stem = Path(filename).stem
    m = re.match(
        r"^section_\d+(?:_(?:source|target))?_(?:train|test|supplemental)(?:_(?:normal|anomaly))?_\d+(?:_(?P<tail>.+))?$",
        stem,
    )
    if m is None or not m.group("tail"):
        return {}
    tokens = m.group("tail").split("_")
    attrs: Dict[str, str] = {}
    for idx in range(0, len(tokens) - 1, 2):
        attrs[tokens[idx]] = tokens[idx + 1]
    if len(tokens) % 2 == 1:
        attrs["tag"] = tokens[-1]
    return attrs


def parse_dcase2023_metadata(
    source: Union[Path, str, Iterable[Union[str, Path, Mapping[str, Any]]]],
    *,
    default_machine_type: Optional[str] = None,
    default_duration_s: float = 10.0,
    license: Optional[str] = "CC-BY-4.0",
    commercial_only: bool = False,
) -> List[InstrumentControllerEvent]:
    """Parse DCASE 2023 Task 2 (`zenodo.org/records/7882613` / `7830345`) metadata CSVs or filenames."""
    base_lic, _ = verify_provenance_license(license, commercial_only=commercial_only)
    rows: List[Dict[str, Any]] = []

    if isinstance(source, (Path, str)):
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"DCASE 2023 metadata path does not exist: {path}")
        if path.is_dir():
            for wav_p in sorted(path.rglob("*.wav")):
                rows.append({"file_name": wav_p.relative_to(path).as_posix()})
        elif path.suffix.lower() in (".jsonl", ".json"):
            text = path.read_text(encoding="utf-8").strip()
            if text.startswith("["):
                rows.extend(json.loads(text))
            else:
                rows.extend(json.loads(line) for line in text.splitlines() if line.strip())
        else:
            raw_lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not raw_lines:
                raise ValueError(f"Empty DCASE 2023 metadata file: {path}")
            first_cells = next(csv.reader([raw_lines[0]]))
            header_candidates = {"file_name", "filename", "wav_path", "machine", "machine_type", "section"}
            if any(c.strip().lower() in header_candidates for c in first_cells):
                reader = csv.DictReader(raw_lines)
                for r in reader:
                    rows.append({k.strip(): v for k, v in r.items() if k is not None})
            else:
                for cells in csv.reader(raw_lines):
                    if not cells:
                        continue
                    rec: Dict[str, Any] = {"file_name": cells[0].strip()}
                    for i in range(1, len(cells) - 1, 2):
                        k_cell = cells[i].strip()
                        if k_cell:
                            rec[k_cell] = cells[i + 1].strip()
                    rows.append(rec)
    else:
        for item in source:
            if isinstance(item, (str, Path)):
                rows.append({"file_name": str(item)})
            elif isinstance(item, Mapping):
                rows.append(dict(item))
            else:
                raise TypeError(f"Unsupported DCASE metadata item: {type(item)!r}")

    events: List[InstrumentControllerEvent] = []
    for idx, row in enumerate(rows):
        row_lic_raw = row.get("license", base_lic)
        row_lic, _ = verify_provenance_license(
            None if row_lic_raw is None else str(row_lic_raw),
            commercial_only=commercial_only,
        )

        fname = str(row.get("file_name") or row.get("filename") or row.get("wav_path") or f"section_00_source_train_normal_{idx:04d}.wav")
        parsed_fn = parse_dcase_filename(Path(fname).name)
        tail_attrs = _extract_dcase_tail_attrs(fname)

        parts = Path(fname).parts
        folder_machine = parts[0] if len(parts) >= 2 and parts[0].lower() not in ("train", "test", "dev_data") else ""
        if len(parts) >= 3 and parts[0].lower() == "dev_data":
            folder_machine = parts[1]

        raw_mtype = str(row.get("machine_type") or row.get("machine") or default_machine_type or folder_machine or "other")
        mtype = normalize_machine_type(raw_mtype, fallback_hint=fname)

        section = str(row.get("section") or parsed_fn["section_or_model_id"] or "section_00").strip()
        if section.isdigit():
            section = f"section_{int(section):02d}"
        domain = str(row.get("domain") or parsed_fn["domain"] or "source").strip().lower()

        explicit_mid = row.get("machine_id")
        if explicit_mid is not None and str(explicit_mid).strip():
            machine_id = str(explicit_mid).strip()
        else:
            unit_tag = tail_attrs.get("id") or tail_attrs.get("m-n") or tail_attrs.get("model") or ""
            suffix = f"_{unit_tag}" if unit_tag else ""
            machine_id = f"{mtype}_{section}_{domain}{suffix}"

        if "fault_flag" in row and row["fault_flag"] not in (None, ""):
            fault_flag = _parse_bool_flag(row["fault_flag"])
        elif "anomaly" in row and row["anomaly"] not in (None, ""):
            fault_flag = _parse_bool_flag(row["anomaly"])
        elif "label" in row and row["label"] not in (None, ""):
            fault_flag = str(row["label"]).strip().lower() in ("anomaly", "abnormal", "1", "fault")
        elif "condition" in row and row["condition"] not in (None, ""):
            fault_flag = str(row["condition"]).strip().lower() in ("anomaly", "abnormal", "1", "fault")
        else:
            fault_flag = bool(parsed_fn["is_anomaly"])

        ts_val = float(row.get("timestamp_s", 0.0) or 0.0)
        dur_raw = row.get("duration_s", default_duration_s)
        dur_val = float(default_duration_s) if dur_raw in (None, "") else float(dur_raw)

        duty_val: Optional[float] = None
        for cand_k in ("duty_cycle_or_rpm", "rpm", "duty_cycle", "vel", "speed", "ac"):
            if cand_k in row and row[cand_k] not in (None, ""):
                try:
                    duty_val = float(row[cand_k])
                    break
                except ValueError:
                    pass
        if duty_val is None:
            for tk, tv in tail_attrs.items():
                if _RPM_OR_DUTY_KEY_RE.search(tk) or tk.endswith("pat"):
                    try:
                        duty_val = float(tv)
                        break
                    except ValueError:
                        continue
        if duty_val is None:
            duty_val = 1.0

        fault_regime = str(
            row.get("fault_regime")
            or row.get("anomaly_type")
            or (tail_attrs.get("fault") or tail_attrs.get("cond") or ("dcase_anomaly" if fault_flag else "normal"))
        )
        ctrl_ev = str(row.get("controller_event") or f"dcase_{mtype}_{domain}_operation")
        speech_det = _parse_bool_flag(row["speech_detected"]) if row.get("speech_detected") not in (None, "") else False
        vad_ivs = _parse_vad_intervals(row.get("vad_intervals"))

        merged_attrs = {**tail_attrs, "split": row.get("split") or parsed_fn["split"], "file_name": fname}
        events.append(
            InstrumentControllerEvent(
                timestamp_s=ts_val,
                duration_s=dur_val,
                machine_id=machine_id,
                machine_type=mtype,
                controller_event=ctrl_ev,
                duty_cycle_or_rpm=duty_val,
                fault_flag=fault_flag,
                speech_detected=speech_det,
                vad_intervals=vad_ivs,
                license=row_lic,
                domain=domain,
                fault_regime=fault_regime if fault_flag else "normal",
                source_schema="dcase2023",
                clip_or_run_id=Path(fname).stem,
                attributes=merged_attrs,
            )
        )
    return events


def _unwrap_bluesky_entry(raw_entry: Any) -> Tuple[str, Dict[str, Any]]:
    if isinstance(raw_entry, (list, tuple)) and len(raw_entry) == 2 and isinstance(raw_entry[1], Mapping):
        return str(raw_entry[0]).strip().lower(), dict(raw_entry[1])
    if isinstance(raw_entry, Mapping):
        if "name" in raw_entry and isinstance(raw_entry.get("doc"), Mapping):
            return str(raw_entry["name"]).strip().lower(), dict(raw_entry["doc"])
        if "doc_type" in raw_entry:
            d = dict(raw_entry)
            dtype = str(d.pop("doc_type")).strip().lower()
            return dtype, d
        if "schema" in raw_entry and isinstance(raw_entry.get("document"), Mapping):
            return str(raw_entry["schema"]).split("/")[-1].strip().lower(), dict(raw_entry["document"])
        if "data_keys" in raw_entry and "run_start" in raw_entry:
            return "descriptor", dict(raw_entry)
        if "descriptor" in raw_entry and "data" in raw_entry:
            return "event" if isinstance(raw_entry["data"], Mapping) else "event_page", dict(raw_entry)
        if "exit_status" in raw_entry and "run_start" in raw_entry:
            return "stop", dict(raw_entry)
        if "plan_name" in raw_entry or ("uid" in raw_entry and "time" in raw_entry):
            return "start", dict(raw_entry)
    raise ValueError(f"Unrecognized Bluesky RunEngine document structure: {raw_entry!r}")


def parse_bluesky_event_stream(
    source: Union[Path, str, Iterable[Any]],
    *,
    license: Optional[str] = "BSD-3-Clause",
    commercial_only: bool = False,
    normalize_timestamps: bool = True,
    include_lifecycle_events: bool = False,
) -> List[InstrumentControllerEvent]:
    """Parse Brookhaven `Bluesky` `RunEngine` (`BSD-3-Clause`) JSONL event-model streams.

    Supports `start` -> `descriptor` -> `event` / `event_page` -> `stop` document streams,
    aligning run-relative timestamps (`t - start.time`) and extracting motor/valve/pump
    setpoints (`duty_cycle_or_rpm`) and hardware fault/abort states.
    """
    base_lic, _ = verify_provenance_license(license, commercial_only=commercial_only)

    raw_docs: List[Any] = []
    if isinstance(source, (Path, str)):
        p = Path(source)
        if p.exists():
            if not p.is_file():
                raise ValueError(f"Bluesky source must be a JSONL/JSON file, got directory: {p}")
            content = p.read_text(encoding="utf-8").strip()
        elif isinstance(source, str) and ("\n" in source or source.lstrip().startswith(("{", "["))):
            content = source.strip()
        else:
            raise FileNotFoundError(f"Bluesky event stream file does not exist: {p}")

        if not content:
            raise ValueError("Bluesky event stream is empty")
        if content.startswith("[") and "\n" not in content:
            parsed = json.loads(content)
            if isinstance(parsed, list) and len(parsed) == 2 and isinstance(parsed[0], str):
                raw_docs.append(parsed)
            elif isinstance(parsed, list):
                raw_docs.extend(parsed)
            else:
                raw_docs.append(parsed)
        else:
            for line_no, line in enumerate(content.splitlines(), start=1):
                s = line.strip()
                if not s:
                    continue
                try:
                    raw_docs.append(json.loads(s))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid Bluesky JSONL at line {line_no}: {exc}") from exc
    else:
        raw_docs.extend(source)

    runs: Dict[str, Dict[str, Any]] = {}
    descriptors: Dict[str, Dict[str, Any]] = {}
    active_run_uid: Optional[str] = None
    events: List[InstrumentControllerEvent] = []
    run_event_counts: Dict[str, int] = {}

    for raw_entry in raw_docs:
        doc_name, doc = _unwrap_bluesky_entry(raw_entry)

        if doc_name == "start":
            uid = str(doc.get("uid") or f"run_{len(runs):04d}")
            t0, _ = _parse_timestamp_value(doc.get("time", 0.0))
            doc_lic_raw = doc.get("license", base_lic)
            run_lic, _ = verify_provenance_license(
                None if doc_lic_raw is None else str(doc_lic_raw),
                commercial_only=commercial_only,
            )
            motors = doc.get("motors") or doc.get("detectors") or []
            first_motor = str(motors[0]) if isinstance(motors, (list, tuple)) and motors else ""
            machine_id = str(
                doc.get("machine_id")
                or doc.get("instrument_id")
                or first_motor
                or doc.get("beamline_id")
                or f"bluesky_{uid[:8]}"
            ).strip()
            machine_type = normalize_machine_type(
                doc.get("machine_type"),
                fallback_hint=f"{machine_id} {doc.get('plan_name', '')} {' '.join(str(m) for m in motors)}",
            )
            runs[uid] = {
                "uid": uid,
                "t0": t0,
                "license": run_lic,
                "machine_id": machine_id,
                "machine_type": machine_type,
                "plan_name": str(doc.get("plan_name") or "bluesky_plan"),
                "domain": str(doc.get("domain") or "source").strip().lower(),
            }
            run_event_counts[uid] = 0
            active_run_uid = uid
            if include_lifecycle_events:
                events.append(
                    InstrumentControllerEvent(
                        timestamp_s=0.0 if normalize_timestamps else max(0.0, t0),
                        machine_id=machine_id,
                        machine_type=machine_type,
                        controller_event=f"start:{runs[uid]['plan_name']}",
                        duty_cycle_or_rpm=0.0,
                        fault_flag=False,
                        license=run_lic,
                        domain=runs[uid]["domain"],
                        source_schema="bluesky",
                        clip_or_run_id=uid,
                    )
                )

        elif doc_name == "descriptor":
            d_uid = str(doc.get("uid") or f"desc_{len(descriptors):04d}")
            r_uid = str(doc.get("run_start") or active_run_uid or "")
            data_keys = doc.get("data_keys") if isinstance(doc.get("data_keys"), Mapping) else {}
            setpoint_keys: List[str] = []
            for k_name, k_meta in data_keys.items():
                units = str(k_meta.get("units", "")) if isinstance(k_meta, Mapping) else ""
                if _RPM_OR_DUTY_KEY_RE.search(str(k_name)) or _RPM_OR_DUTY_KEY_RE.search(units):
                    setpoint_keys.append(str(k_name))
            descriptors[d_uid] = {
                "uid": d_uid,
                "run_start": r_uid,
                "stream_name": str(doc.get("name") or "primary"),
                "setpoint_keys": setpoint_keys,
                "data_keys": list(data_keys.keys()),
            }
            if r_uid in runs and runs[r_uid]["machine_type"] == "other":
                hint = " ".join(list(data_keys.keys()))
                runs[r_uid]["machine_type"] = normalize_machine_type(None, fallback_hint=hint)

        elif doc_name in ("event", "event_page"):
            d_uid = str(doc.get("descriptor") or "")
            desc_info = descriptors.get(d_uid, {})
            r_uid = str(desc_info.get("run_start") or doc.get("run_start") or active_run_uid or "")
            run_info = runs.get(
                r_uid,
                {
                    "uid": r_uid or "bluesky_run",
                    "t0": 0.0,
                    "license": base_lic,
                    "machine_id": str(doc.get("machine_id") or "bluesky_instrument_01"),
                    "machine_type": normalize_machine_type(doc.get("machine_type"), fallback_hint="valve"),
                    "plan_name": "bluesky_stream",
                    "domain": "source",
                },
            )

            if doc_name == "event_page":
                data_map = doc.get("data") or {}
                times_seq = doc.get("time") or []
                n_rows = len(times_seq)
                expanded_docs = []
                for i in range(n_rows):
                    row_data = {k: vals[i] for k, vals in data_map.items() if i < len(vals)}
                    expanded_docs.append(
                        {
                            "time": times_seq[i],
                            "seq_num": (doc.get("seq_num") or list(range(1, n_rows + 1)))[i],
                            "data": row_data,
                            "timestamps": {},
                        }
                    )
            else:
                expanded_docs = [doc]

            for ev_doc in expanded_docs:
                ev_t, _ = _parse_timestamp_value(ev_doc.get("time", run_info["t0"]))
                if normalize_timestamps:
                    rel_t = ev_t - float(run_info["t0"])
                    if rel_t < -1e-6:
                        raise ValueError(
                            f"Bluesky event time {ev_t} precedes run start time {run_info['t0']}"
                        )
                    ts_s = max(0.0, rel_t)
                else:
                    ts_s = max(0.0, ev_t)

                data = ev_doc.get("data") if isinstance(ev_doc.get("data"), Mapping) else {}
                ev_lic_raw = ev_doc.get("license", data.get("license", run_info["license"]))
                ev_lic, _ = verify_provenance_license(
                    None if ev_lic_raw is None else str(ev_lic_raw),
                    commercial_only=commercial_only,
                )

                duty_val: Optional[float] = None
                preferred_keys = list(desc_info.get("setpoint_keys", [])) + [
                    k for k in data.keys() if _RPM_OR_DUTY_KEY_RE.search(str(k))
                ]
                for pk in preferred_keys:
                    if pk in data and _is_real_number(data[pk]):
                        duty_val = float(data[pk])
                        break
                if duty_val is None:
                    for k, v in data.items():
                        if str(k).lower() not in ("fault", "fault_flag", "error", "alarm", "speech_detected") and _is_real_number(v):
                            duty_val = float(v)
                            break
                if duty_val is None:
                    duty_val = 0.0

                fault_flag = False
                fault_regime = "normal"
                for fk in ("fault_flag", "fault", "alarm", "error", "stall", "status"):
                    if fk in data and data[fk] not in (None, ""):
                        raw_fv = data[fk]
                        if isinstance(raw_fv, str) and raw_fv.strip().lower() in _FAULT_STATUS_TOKENS:
                            fault_flag = True
                            fault_regime = raw_fv.strip().lower()
                        elif not isinstance(raw_fv, str) or raw_fv.strip().lower() not in _NORMAL_STATUS_TOKENS:
                            fault_flag = _parse_bool_flag(raw_fv)
                            if fault_flag:
                                fault_regime = str(data.get("fault_regime") or fk)
                        break

                dur_raw = ev_doc.get("duration_s", data.get("duration_s"))
                dur_val = None if dur_raw in (None, "") else float(dur_raw)
                speech_det = _parse_bool_flag(
                    ev_doc.get("speech_detected", data.get("speech_detected", False))
                )
                vad_ivs = _parse_vad_intervals(
                    ev_doc.get("vad_intervals", data.get("vad_intervals"))
                )
                seq_num = int(ev_doc.get("seq_num", run_event_counts.get(r_uid, 0) + 1))
                ctrl_name = str(
                    data.get("controller_event")
                    or data.get("action")
                    or f"{run_info['plan_name']}:{desc_info.get('stream_name', 'primary')}:step_{seq_num}"
                )
                ev_mid = str(ev_doc.get("machine_id") or data.get("machine_id") or run_info["machine_id"])
                ev_mtype = normalize_machine_type(
                    ev_doc.get("machine_type") or data.get("machine_type") or run_info["machine_type"],
                    fallback_hint=f"{ev_mid} {' '.join(str(k) for k in data.keys())}",
                )

                events.append(
                    InstrumentControllerEvent(
                        timestamp_s=ts_s,
                        duration_s=dur_val,
                        machine_id=ev_mid,
                        machine_type=ev_mtype,
                        controller_event=ctrl_name,
                        duty_cycle_or_rpm=duty_val,
                        fault_flag=fault_flag,
                        speech_detected=speech_det,
                        vad_intervals=vad_ivs,
                        license=ev_lic,
                        domain=str(ev_doc.get("domain") or run_info["domain"]),
                        fault_regime=fault_regime if fault_flag else "normal",
                        source_schema="bluesky",
                        clip_or_run_id=str(run_info["uid"]),
                        attributes={"seq_num": seq_num, "data": dict(data)},
                    )
                )
                run_event_counts[r_uid] = run_event_counts.get(r_uid, 0) + 1

        elif doc_name == "stop":
            r_uid = str(doc.get("run_start") or active_run_uid or "")
            run_info = runs.get(r_uid)
            if run_info is None:
                continue
            stop_t, _ = _parse_timestamp_value(doc.get("time", run_info["t0"]))
            ts_s = max(0.0, stop_t - float(run_info["t0"])) if normalize_timestamps else max(0.0, stop_t)
            exit_status = str(doc.get("exit_status") or "success").strip().lower()
            is_fault_stop = exit_status not in ("success", "ok", "normal", "")
            if is_fault_stop or include_lifecycle_events or run_event_counts.get(r_uid, 0) == 0:
                reason = str(doc.get("reason") or exit_status or "stop").strip()
                events.append(
                    InstrumentControllerEvent(
                        timestamp_s=ts_s,
                        duration_s=None,
                        machine_id=run_info["machine_id"],
                        machine_type=run_info["machine_type"],
                        controller_event=f"stop:{exit_status}",
                        duty_cycle_or_rpm=0.0,
                        fault_flag=is_fault_stop,
                        license=run_info["license"],
                        domain=run_info["domain"],
                        fault_regime=reason.lower().replace(" ", "_") if is_fault_stop else "normal",
                        source_schema="bluesky",
                        clip_or_run_id=run_info["uid"],
                        attributes={"exit_status": exit_status, "reason": reason},
                    )
                )
        else:
            raise ValueError(f"Unsupported Bluesky document name: {doc_name!r}")

    return events


def parse_plateshuttle_logs(
    source: Union[Path, str, Iterable[Mapping[str, Any]]],
    *,
    license: Optional[str] = "MIT",
    commercial_only: bool = False,
    normalize_timestamps: bool = True,
) -> List[InstrumentControllerEvent]:
    """Parse `PlateShuttle` (`10.5281/zenodo.15357369`, `MIT`) device operation logs.

    Ingests CSV/TSV/JSONL rows with `(timestamp, device, operation, duration_s, status)`
    plus optional `duty_cycle_or_rpm`, `speech_detected`, `vad_intervals`, and `license`.
    """
    base_lic, _ = verify_provenance_license(license, commercial_only=commercial_only)
    raw_rows: List[Dict[str, Any]] = []

    if isinstance(source, (Path, str)):
        p = Path(source)
        if not p.is_file():
            raise FileNotFoundError(f"PlateShuttle log file does not exist: {p}")
        text = p.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError(f"PlateShuttle log file is empty: {p}")
        if p.suffix.lower() in (".jsonl", ".json") or text.startswith(("{", "[")):
            if text.startswith("["):
                raw_rows.extend(json.loads(text))
            else:
                raw_rows.extend(json.loads(ln) for ln in text.splitlines() if ln.strip())
        else:
            delim = "\t" if p.suffix.lower() == ".tsv" or ("\t" in text.splitlines()[0] and "," not in text.splitlines()[0]) else ","
            for row in csv.DictReader(text.splitlines(), delimiter=delim):
                raw_rows.append({k.strip(): v for k, v in row.items() if k is not None})
    else:
        for item in source:
            raw_rows.append(dict(item))

    if not raw_rows:
        return []

    parsed_ts: List[Tuple[float, bool]] = []
    for row in raw_rows:
        ts_field = row.get("timestamp_s") if row.get("timestamp_s") not in (None, "") else row.get("timestamp")
        if ts_field in (None, ""):
            raise ValueError(f"PlateShuttle row missing 'timestamp' / 'timestamp_s': {row!r}")
        parsed_ts.append(_parse_timestamp_value(ts_field))

    any_wallclock = any(is_wc for _, is_wc in parsed_ts)
    t0 = min(t for t, _ in parsed_ts) if (normalize_timestamps and any_wallclock) else 0.0

    events: List[InstrumentControllerEvent] = []
    for row, (raw_t, _) in zip(raw_rows, parsed_ts):
        row_lic_raw = row.get("license", base_lic)
        row_lic, _ = verify_provenance_license(
            None if row_lic_raw is None else str(row_lic_raw),
            commercial_only=commercial_only,
        )

        device = str(row.get("device") or row.get("machine_id") or "").strip()
        if not device:
            raise ValueError(f"PlateShuttle row missing 'device' / 'machine_id': {row!r}")
        operation = str(row.get("operation") or row.get("controller_event") or "").strip()
        if not operation:
            raise ValueError(f"PlateShuttle row missing 'operation' / 'controller_event': {row!r}")

        dur_raw = row.get("duration_s")
        dur_val = None if dur_raw in (None, "") else float(dur_raw)

        status_str = str(row.get("status") or "OK").strip()
        status_low = status_str.lower()
        if "fault_flag" in row and row["fault_flag"] not in (None, ""):
            fault_flag = _parse_bool_flag(row["fault_flag"])
        elif any(tok in status_low for tok in _FAULT_STATUS_TOKENS):
            fault_flag = True
        elif status_low in _NORMAL_STATUS_TOKENS:
            fault_flag = False
        else:
            fault_flag = _parse_bool_flag(status_str)

        duty_val: Optional[float] = None
        for dk in ("duty_cycle_or_rpm", "rpm", "duty_cycle", "speed"):
            if dk in row and row[dk] not in (None, ""):
                duty_val = float(row[dk])
                break
        if duty_val is None:
            m_emb = _EMBEDDED_RPM_RE.search(operation)
            if m_emb is not None:
                val_f = float(m_emb.group("val"))
                unit_s = m_emb.group("unit").lower()
                duty_val = val_f / 100.0 if unit_s in ("%", "pct") else val_f
            else:
                duty_val = 0.0 if operation.lower() in ("idle", "wait", "park", "stop") else 1.0

        mtype = normalize_machine_type(row.get("machine_type"), fallback_hint=f"{device} {operation}")
        speech_det = _parse_bool_flag(row["speech_detected"]) if row.get("speech_detected") not in (None, "") else False
        vad_ivs = _parse_vad_intervals(row.get("vad_intervals"))
        fault_regime = str(row.get("fault_regime") or (status_low if fault_flag else "normal"))

        events.append(
            InstrumentControllerEvent(
                timestamp_s=max(0.0, raw_t - t0),
                duration_s=dur_val,
                machine_id=device,
                machine_type=mtype,
                controller_event=operation,
                duty_cycle_or_rpm=duty_val,
                fault_flag=fault_flag,
                speech_detected=speech_det,
                vad_intervals=vad_ivs,
                license=row_lic,
                domain=str(row.get("domain") or "source"),
                fault_regime=fault_regime,
                source_schema="plateshuttle",
                clip_or_run_id=str(row.get("run_id") or row.get("plate_id") or ""),
                attributes={"status": status_str},
            )
        )
    return events


def _detect_log_schema(source: Union[Path, str, Iterable[Any]]) -> str:
    if isinstance(source, (Path, str)):
        p = Path(source)
        if p.is_dir():
            return "dcase2023"
        if p.is_file():
            head = ""
            with p.open("r", encoding="utf-8") as fh:
                for _ in range(5):
                    ln = fh.readline()
                    if not ln:
                        break
                    if ln.strip():
                        head = ln.strip()
                        break
            if head.startswith(("{", "[")):
                obj = json.loads(head) if not head.startswith("[") or "\n" in p.read_text(encoding="utf-8") else json.loads(p.read_text(encoding="utf-8"))
                sample = obj[0] if isinstance(obj, list) and obj else obj
                if isinstance(sample, (list, tuple)) and len(sample) == 2 and sample[0] in ("start", "descriptor", "event", "stop"):
                    return "bluesky"
                if isinstance(sample, Mapping):
                    if ("name" in sample and "doc" in sample) or "plan_name" in sample or "data_keys" in sample or "exit_status" in sample:
                        return "bluesky"
                    if "device" in sample and "operation" in sample:
                        return "plateshuttle"
                    if "file_name" in sample or "filename" in sample:
                        return "dcase2023"
                return "canonical"
            cols = {c.strip().lower() for c in next(csv.reader([head]))}
            if "device" in cols and "operation" in cols:
                return "plateshuttle"
            if "file_name" in cols or "filename" in cols or any("section_" in c for c in cols):
                return "dcase2023"
            return "canonical"
    return "canonical"


def ingest_instrument_logs(
    source: Union[Path, str, Iterable[Any]],
    *,
    schema: LogSchema = "auto",
    license: Optional[str] = None,
    commercial_only: bool = False,
) -> List[InstrumentControllerEvent]:
    """Unified fail-closed dispatcher across DCASE 2023, Bluesky, PlateShuttle, and canonical logs."""
    eff_schema = _detect_log_schema(source) if schema == "auto" else schema
    if eff_schema == "dcase2023":
        return parse_dcase2023_metadata(
            source,
            license="CC-BY-4.0" if license is None else license,
            commercial_only=commercial_only,
        )
    if eff_schema == "bluesky":
        return parse_bluesky_event_stream(
            source,
            license="BSD-3-Clause" if license is None else license,
            commercial_only=commercial_only,
        )
    if eff_schema == "plateshuttle":
        return parse_plateshuttle_logs(
            source,
            license="MIT" if license is None else license,
            commercial_only=commercial_only,
        )
    if eff_schema == "canonical":
        rows: List[Mapping[str, Any]] = []
        if isinstance(source, (Path, str)):
            p = Path(source)
            text = p.read_text(encoding="utf-8").strip()
            if p.suffix.lower() in (".jsonl", ".json") or text.startswith(("{", "[")):
                rows = json.loads(text) if text.startswith("[") else [json.loads(ln) for ln in text.splitlines() if ln.strip()]
            else:
                rows = list(csv.DictReader(text.splitlines()))
        else:
            for item in source:
                if isinstance(item, InstrumentControllerEvent):
                    verify_provenance_license(item.license, commercial_only=commercial_only)
                    rows.append(item.to_dict())
                elif isinstance(item, Mapping):
                    rows.append(item)
                else:
                    raise TypeError(f"Unsupported canonical event item: {type(item)!r}")

        out: List[InstrumentControllerEvent] = []
        for r in rows:
            raw_lic = r.get("license") if r.get("license") not in (None, "") else license
            canon_lic, _ = verify_provenance_license(
                None if raw_lic is None else str(raw_lic),
                commercial_only=commercial_only,
            )
            dur_raw = r.get("duration_s")
            out.append(
                InstrumentControllerEvent(
                    timestamp_s=float(r["timestamp_s"]),
                    duration_s=None if dur_raw in (None, "") else float(dur_raw),
                    machine_id=str(r["machine_id"]),
                    machine_type=str(r.get("machine_type") or "other"),
                    controller_event=str(r.get("controller_event") or "event"),
                    duty_cycle_or_rpm=float(r.get("duty_cycle_or_rpm", 0.0) or 0.0),
                    fault_flag=_parse_bool_flag(r.get("fault_flag", False)),
                    speech_detected=_parse_bool_flag(r.get("speech_detected", False)),
                    vad_intervals=_parse_vad_intervals(r.get("vad_intervals")),
                    license=canon_lic,
                    domain=str(r.get("domain") or "source"),
                    fault_regime=r.get("fault_regime"),
                    source_schema="canonical",
                    clip_or_run_id=str(r.get("clip_or_run_id") or ""),
                    attributes=dict(r.get("attributes") or {}),
                )
            )
        return out
    raise ValueError(f"Unknown instrument log schema={schema!r}")


@dataclass
class AlignedAcousticWindow:
    """Strictly causal `[window_start_s, window_end_s]` audio window aligned with controller state."""

    window_index: int
    window_start_s: float
    window_end_s: float
    sample_rate_hz: int
    machine_id: str
    machine_type: str
    domain: str
    license: str
    duty_cycle_or_rpm: float
    fault_flag: bool
    fault_regime: str
    active_events: Tuple[str, ...]
    speech_detected: bool
    vad_intervals_s: Tuple[Tuple[float, float], ...]
    waveform: np.ndarray


class CausalAcousticWindowAligner:
    """Causal streaming window slicer and discrete controller-state aligner (`2.0 s`, `hop=0.5 s`).

    Guarantees strict temporal causality: for every window `[window_start_s, window_end_s]`,
    controller events with `timestamp_s > window_end_s` are completely excluded, and interval
    events extending past `window_end_s` are causally clipped to `window_end_s`.
    """

    def __init__(
        self,
        *,
        sample_rate_hz: int = SR,
        window_s: float = 2.0,
        hop_s: float = 0.5,
        commercial_only: bool = False,
        include_tail: bool = False,
    ) -> None:
        if isinstance(sample_rate_hz, bool) or not isinstance(sample_rate_hz, int) or sample_rate_hz < 8000:
            raise ValueError(f"sample_rate_hz must be an integer >= 8000, got {sample_rate_hz!r}")
        if not (math.isfinite(window_s) and math.isfinite(hop_s)) or window_s <= 0.0 or hop_s <= 0.0:
            raise ValueError(f"window_s ({window_s}) and hop_s ({hop_s}) must be finite and > 0")
        self.sample_rate_hz = int(sample_rate_hz)
        self.window_s = float(window_s)
        self.hop_s = float(hop_s)
        self.commercial_only = bool(commercial_only)
        self.include_tail = bool(include_tail)

    def align(
        self,
        waveform: np.ndarray,
        events: Sequence[InstrumentControllerEvent],
        *,
        machine_id: Optional[str] = None,
        stream_start_s: float = 0.0,
        default_machine_type: str = "other",
        default_license: Optional[str] = None,
    ) -> List[AlignedAcousticWindow]:
        arr = np.asarray(waveform, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=1, dtype=np.float32)
        arr = np.ascontiguousarray(arr.ravel(), dtype=np.float32)
        if arr.size == 0:
            raise ValueError("Cannot align empty audio waveform")
        if not np.isfinite(arr).all():
            raise ValueError("Waveform contains NaN or Inf")
        if not math.isfinite(stream_start_s) or stream_start_s < 0.0:
            raise ValueError(f"stream_start_s must be finite and >= 0, got {stream_start_s!r}")

        if machine_id is not None:
            filtered = [ev for ev in events if ev.machine_id == machine_id]
        else:
            unique_mids = sorted({ev.machine_id for ev in events})
            if len(unique_mids) > 1:
                raise ValueError(
                    f"Events span multiple machine_ids {unique_mids}; specify machine_id explicitly "
                    "to prevent cross-machine state mixing"
                )
            filtered = list(events)
            machine_id = unique_mids[0] if unique_mids else "unassigned_machine"

        for ev in filtered:
            verify_provenance_license(ev.license, commercial_only=self.commercial_only)

        if filtered:
            eff_lic = filtered[0].license
            eff_mtype = filtered[0].machine_type
            eff_domain = filtered[0].domain
        else:
            eff_lic, _ = verify_provenance_license(default_license, commercial_only=self.commercial_only)
            eff_mtype = normalize_machine_type(default_machine_type, fallback_hint=machine_id)
            eff_domain = "source"

        sorted_events = sorted(filtered, key=lambda e: e.timestamp_s)

        win_n = max(1, int(round(self.window_s * self.sample_rate_hz)))
        hop_n = max(1, int(round(self.hop_s * self.sample_rate_hz)))
        if arr.size < win_n:
            if not self.include_tail:
                raise ValueError(
                    f"Waveform length ({arr.size} samples, {arr.size / self.sample_rate_hz:.3f}s) is shorter "
                    f"than causal window_s={self.window_s}s ({win_n} samples)"
                )
            starts = [0]
        else:
            starts = list(range(0, arr.size - win_n + 1, hop_n))
            if self.include_tail and starts[-1] != arr.size - win_n:
                starts.append(arr.size - win_n)

        windows: List[AlignedAcousticWindow] = []
        for w_idx, s_idx in enumerate(starts):
            e_idx = min(arr.size, s_idx + win_n)
            w_start = float(stream_start_s) + float(s_idx) / float(self.sample_rate_hz)
            w_end = float(stream_start_s) + float(e_idx) / float(self.sample_rate_hz)

            # STRICT CAUSALITY GATE: exclude every event after w_end (zero future lookahead)
            causal_events = [ev for ev in sorted_events if ev.timestamp_s <= w_end + 1e-12]

            active_names: List[str] = []
            weighted_duty_num = 0.0
            weighted_duty_den = 0.0
            point_setpoints_in_win: List[float] = []
            last_prior_point_duty: Optional[float] = None
            win_fault = False
            win_fault_regime = "normal"
            win_speech_flag = False
            win_vad: List[Tuple[float, float]] = []

            for ev in causal_events:
                for iv_lo, iv_hi in ev.vad_intervals:
                    c_lo = max(w_start, iv_lo)
                    c_hi = min(w_end, iv_hi)
                    if c_hi > c_lo:
                        win_vad.append((c_lo, c_hi))

                if ev.duration_s is not None and ev.duration_s > 0.0:
                    # Clip active interval end to w_end so future completion time never leaks
                    causal_ev_end = min(ev.timestamp_s + ev.duration_s, w_end)
                    ov_lo = max(w_start, ev.timestamp_s)
                    ov_hi = causal_ev_end
                    overlap = ov_hi - ov_lo
                    if overlap > 1e-12:
                        active_names.append(ev.controller_event)
                        weighted_duty_num += overlap * ev.duty_cycle_or_rpm
                        weighted_duty_den += overlap
                        if ev.fault_flag:
                            win_fault = True
                            win_fault_regime = ev.fault_regime or "fault"
                        if ev.speech_detected:
                            win_speech_flag = True
                            win_vad.append((ov_lo, ov_hi))
                else:
                    # Instantaneous / zero-order-hold point event at ev.timestamp_s <= w_end
                    if ev.timestamp_s < w_start - 1e-12:
                        last_prior_point_duty = ev.duty_cycle_or_rpm
                    elif w_start - 1e-12 <= ev.timestamp_s <= w_end + 1e-12:
                        # Boundary note: a point event at exact w_end belongs to [w_start, w_end]
                        active_names.append(ev.controller_event)
                        point_setpoints_in_win.append(ev.duty_cycle_or_rpm)
                        if ev.fault_flag:
                            win_fault = True
                            win_fault_regime = ev.fault_regime or "fault"
                        if ev.speech_detected:
                            win_speech_flag = True
                            win_vad.append((w_start, w_end))

            if weighted_duty_den > 0.0:
                eff_duty = weighted_duty_num / weighted_duty_den
            elif point_setpoints_in_win:
                eff_duty = float(point_setpoints_in_win[-1])
            elif last_prior_point_duty is not None:
                eff_duty = float(last_prior_point_duty)
            else:
                eff_duty = 0.0

            windows.append(
                AlignedAcousticWindow(
                    window_index=w_idx,
                    window_start_s=round(w_start, 6),
                    window_end_s=round(w_end, 6),
                    sample_rate_hz=self.sample_rate_hz,
                    machine_id=machine_id,
                    machine_type=eff_mtype,
                    domain=eff_domain,
                    license=eff_lic,
                    duty_cycle_or_rpm=float(eff_duty),
                    fault_flag=win_fault,
                    fault_regime=win_fault_regime if win_fault else "normal",
                    active_events=tuple(active_names),
                    speech_detected=win_speech_flag,
                    vad_intervals_s=tuple(_merge_intervals(win_vad)),
                    waveform=arr[s_idx:e_idx].copy(),
                )
            )
        return windows


@dataclass
class RedactedAcousticWindow:
    """Audio window certified to have passed through `VoiceRedactionGate` prior to featurization."""

    window_index: int
    window_start_s: float
    window_end_s: float
    sample_rate_hz: int
    machine_id: str
    machine_type: str
    domain: str
    license: str
    duty_cycle_or_rpm: float
    fault_flag: bool
    fault_regime: str
    active_events: Tuple[str, ...]
    redaction_mode: RedactionMode
    redaction_applied: bool
    was_redacted: bool
    redacted_duration_s: float
    redaction_reasons: Tuple[str, ...]
    waveform: np.ndarray


@dataclass(frozen=True)
class VoiceRedactionAuditReport:
    """Privacy audit report emitted by `VoiceRedactionGate`."""

    mode: RedactionMode
    total_window_count: int
    retained_window_count: int
    redacted_window_count: int
    redacted_duration_s: float
    redacted_sample_count: int
    explicit_vad_redactions: int
    event_flag_redactions: int
    spectral_fallback_redactions: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class VoiceRedactionGate:
    """Privacy-first voice/speech redaction gate enforced BEFORE acoustic feature extraction.

    Supports:
      - `mode="drop"`: drops any window overlapping explicit `speech_intervals_s`, controller
        `speech_detected=True` / `vad_intervals_s`, or spectral voice-band harmonicity fallback.
      - `mode="mask"`: overwrites speech-flagged raw waveform samples with exact `0.0` BEFORE
        `log_mel` or spectral feature extraction ever executes.
    """

    def __init__(
        self,
        *,
        mode: RedactionMode = "drop",
        enable_spectral_vad_fallback: bool = True,
        speech_band_hz: Tuple[float, float] = SPEECH_BAND_HZ,
        min_speech_rms: float = 0.008,
        voice_band_ratio_threshold: float = 0.35,
        harmonicity_threshold: float = 0.45,
    ) -> None:
        if mode not in ("drop", "mask"):
            raise ValueError(f"Unsupported redaction mode={mode!r}; expected 'drop' or 'mask'")
        self.mode: RedactionMode = mode
        self.enable_spectral_vad_fallback = bool(enable_spectral_vad_fallback)
        self.speech_band_hz = (float(speech_band_hz[0]), float(speech_band_hz[1]))
        self.min_speech_rms = float(min_speech_rms)
        self.voice_band_ratio_threshold = float(voice_band_ratio_threshold)
        self.harmonicity_threshold = float(harmonicity_threshold)

    def detect_spectral_speech(
        self,
        waveform: np.ndarray,
        sample_rate_hz: int = SR,
    ) -> Tuple[bool, List[Tuple[float, float]]]:
        """Detect unannotated human speech via `[300, 3400] Hz` energy ratio + tonal harmonicity.

        Returns `(speech_present, relative_speech_intervals_s)` within `waveform`.
        Stationary broadband noise and out-of-band machine tones (`< 300 Hz` or `> 3400 Hz`)
        do not trigger false speech flags.
        """
        x = np.asarray(waveform, dtype=np.float64).ravel()
        if x.size == 0 or float(np.sqrt(np.mean(x * x))) < self.min_speech_rms:
            return False, []

        n_fft = min(N_FFT, max(256, 1 << (x.size - 1).bit_length()))
        if x.size < n_fft:
            x_pad = np.pad(x, (0, n_fft - x.size))
        else:
            x_pad = x
        hop = max(1, n_fft // 2)
        frames = sliding_window_view(x_pad, n_fft)[::hop]
        win = np.hanning(n_fft)
        power = np.abs(np.fft.rfft(frames * win, axis=1)) ** 2
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate_hz))

        lo_hz, hi_hz = self.speech_band_hz
        band_mask = (freqs >= lo_hz) & (freqs <= hi_hz)
        if not np.any(band_mask):
            return False, []

        frame_rms = np.sqrt(np.mean(frames * frames, axis=1))
        total_power = np.sum(power, axis=1) + 1e-12
        band_power = power[:, band_mask]
        band_sum = np.sum(band_power, axis=1)
        band_ratio = band_sum / total_power

        # Spectral flatness inside [300, 3400] Hz: ~1.0 for white noise, << 0.5 for voiced formants/tones
        geo_mean = np.exp(np.mean(np.log(band_power + 1e-15), axis=1))
        arith_mean = np.mean(band_power, axis=1) + 1e-15
        tonal_harmonicity = np.clip(1.0 - (geo_mean / arith_mean), 0.0, 1.0)

        flagged_frames = (
            (frame_rms >= self.min_speech_rms)
            & (band_ratio >= self.voice_band_ratio_threshold)
            & (tonal_harmonicity >= self.harmonicity_threshold)
        )
        if not bool(np.any(flagged_frames)):
            return False, []

        dur_total = float(x.size) / float(sample_rate_hz)
        rel_intervals: List[Tuple[float, float]] = []
        for f_idx, is_sp in enumerate(flagged_frames):
            if is_sp:
                t_lo = max(0.0, float(f_idx * hop) / float(sample_rate_hz))
                t_hi = min(dur_total, float(f_idx * hop + n_fft) / float(sample_rate_hz))
                if t_hi > t_lo:
                    rel_intervals.append((t_lo, t_hi))
        return True, _merge_intervals(rel_intervals)

    def redact(
        self,
        windows: Sequence[AlignedAcousticWindow],
        *,
        speech_intervals_s: Optional[Sequence[Tuple[float, float]]] = None,
    ) -> Tuple[List[RedactedAcousticWindow], VoiceRedactionAuditReport]:
        """Enforce speech redaction on aligned causal windows BEFORE feature extraction."""
        explicit_ivs = _merge_intervals(_parse_vad_intervals(speech_intervals_s))

        retained: List[RedactedAcousticWindow] = []
        redacted_win_count = 0
        redacted_samples_total = 0
        timeline_redacted_spans: List[Tuple[float, float]] = []
        explicit_count = 0
        event_flag_count = 0
        spectral_count = 0

        for win in windows:
            w_lo = win.window_start_s
            w_hi = win.window_end_s
            sr = win.sample_rate_hz
            wav = np.asarray(win.waveform, dtype=np.float32).copy()
            n_samp = wav.size

            reasons: List[str] = []
            win_spans: List[Tuple[float, float]] = []

            # 1. Explicit speech_intervals_s argument (causally clipped to [w_lo, w_hi])
            exp_hits = [
                (max(w_lo, s_lo), min(w_hi, s_hi))
                for s_lo, s_hi in explicit_ivs
                if min(w_hi, s_hi) > max(w_lo, s_lo)
            ]
            if exp_hits:
                reasons.append("explicit_vad_interval")
                win_spans.extend(exp_hits)
                explicit_count += 1

            # 2. Controller event speech_detected / vad_intervals_s
            if win.speech_detected or win.vad_intervals_s:
                reasons.append("controller_speech_flag")
                event_flag_count += 1
                if win.vad_intervals_s:
                    win_spans.extend(win.vad_intervals_s)
                if win.speech_detected:
                    win_spans.append((w_lo, w_hi))

            # 3. Spectral voice-band energy + harmonicity fallback on unmasked samples
            if self.enable_spectral_vad_fallback:
                probe_wav = wav.copy()
                for s_lo, s_hi in _merge_intervals(win_spans):
                    i0 = max(0, int(math.floor((s_lo - w_lo) * sr)))
                    i1 = min(n_samp, int(math.ceil((s_hi - w_lo) * sr)))
                    probe_wav[i0:i1] = 0.0
                spec_hit, rel_ivs = self.detect_spectral_speech(probe_wav, sample_rate_hz=sr)
                if spec_hit:
                    reasons.append("spectral_voice_fallback")
                    spectral_count += 1
                    # Mask entire window when unannotated room conversation is detected
                    win_spans.extend((w_lo + r0, min(w_hi, w_lo + r1)) for r0, r1 in rel_ivs)
                    win_spans.append((w_lo, w_hi))

            merged_win_spans = _merge_intervals(win_spans)
            if not merged_win_spans:
                retained.append(
                    RedactedAcousticWindow(
                        window_index=win.window_index,
                        window_start_s=w_lo,
                        window_end_s=w_hi,
                        sample_rate_hz=sr,
                        machine_id=win.machine_id,
                        machine_type=win.machine_type,
                        domain=win.domain,
                        license=win.license,
                        duty_cycle_or_rpm=win.duty_cycle_or_rpm,
                        fault_flag=win.fault_flag,
                        fault_regime=win.fault_regime,
                        active_events=win.active_events,
                        redaction_mode=self.mode,
                        redaction_applied=True,
                        was_redacted=False,
                        redacted_duration_s=0.0,
                        redaction_reasons=(),
                        waveform=wav,
                    )
                )
                continue

            redacted_win_count += 1
            if self.mode == "drop":
                timeline_redacted_spans.append((w_lo, w_hi))
                redacted_samples_total += n_samp
                continue

            # mode == "mask": zero-out exact waveform samples BEFORE feature extraction
            sample_mask = np.zeros(n_samp, dtype=bool)
            for s_lo, s_hi in merged_win_spans:
                i0 = max(0, int(math.floor((s_lo - w_lo) * sr)))
                i1 = min(n_samp, int(math.ceil((s_hi - w_lo) * sr)))
                sample_mask[i0:i1] = True
                timeline_redacted_spans.append((s_lo, s_hi))
            wav[sample_mask] = 0.0
            n_masked = int(sample_mask.sum())
            redacted_samples_total += n_masked
            masked_dur = float(n_masked) / float(sr)

            retained.append(
                RedactedAcousticWindow(
                    window_index=win.window_index,
                    window_start_s=w_lo,
                    window_end_s=w_hi,
                    sample_rate_hz=sr,
                    machine_id=win.machine_id,
                    machine_type=win.machine_type,
                    domain=win.domain,
                    license=win.license,
                    duty_cycle_or_rpm=win.duty_cycle_or_rpm,
                    fault_flag=win.fault_flag,
                    fault_regime=win.fault_regime,
                    active_events=win.active_events,
                    redaction_mode=self.mode,
                    redaction_applied=True,
                    was_redacted=True,
                    redacted_duration_s=round(masked_dur, 6),
                    redaction_reasons=tuple(reasons),
                    waveform=wav,
                )
            )

        merged_timeline = _merge_intervals(timeline_redacted_spans)
        total_redacted_s = round(sum(hi - lo for lo, hi in merged_timeline), 6)
        audit = VoiceRedactionAuditReport(
            mode=self.mode,
            total_window_count=len(windows),
            retained_window_count=len(retained),
            redacted_window_count=redacted_win_count,
            redacted_duration_s=total_redacted_s,
            redacted_sample_count=redacted_samples_total,
            explicit_vad_redactions=explicit_count,
            event_flag_redactions=event_flag_count,
            spectral_fallback_redactions=spectral_count,
        )
        return retained, audit


@dataclass
class AlignedFeatureWindow:
    """Privacy-safe regime-conditioned acoustic feature window (`raw_audio_kept=False`)."""

    window_index: int
    window_start_s: float
    window_end_s: float
    sample_rate_hz: int
    machine_id: str
    machine_type: str
    domain: str
    license: str
    duty_cycle_or_rpm: float
    normalized_duty_or_rpm: float
    fault_flag: bool
    fault_regime: str
    active_events: Tuple[str, ...]
    was_redacted: bool
    redacted_duration_s: float
    speech_band_dropped: bool
    raw_audio_kept: bool
    raw_audio_saved: bool
    retained_bands_hz: List[List[int]]
    acoustic_features: np.ndarray
    regime_context: np.ndarray
    features: np.ndarray
    conditioned_mel: np.ndarray

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "schema": PIPELINE_SCHEMA,
            "window_index": self.window_index,
            "window_start_s": self.window_start_s,
            "window_end_s": self.window_end_s,
            "sample_rate_hz": self.sample_rate_hz,
            "machine_id": self.machine_id,
            "machine_type": self.machine_type,
            "domain": self.domain,
            "license": self.license,
            "duty_cycle_or_rpm": self.duty_cycle_or_rpm,
            "normalized_duty_or_rpm": self.normalized_duty_or_rpm,
            "fault_flag": self.fault_flag,
            "fault_regime": self.fault_regime,
            "active_events": list(self.active_events),
            "was_redacted": self.was_redacted,
            "redacted_duration_s": self.redacted_duration_s,
            "speech_band_dropped": self.speech_band_dropped,
            "raw_audio_kept": self.raw_audio_kept,
            "raw_audio_saved": self.raw_audio_saved,
            "retained_bands_hz": self.retained_bands_hz,
            "feature_dim": int(self.features.shape[0]),
            "mel_shape": list(self.conditioned_mel.shape),
        }


_NOMINAL_REGIME_SCALES: Dict[str, float] = {
    "valve": 100.0,
    "pump": 2000.0,
    "centrifuge": 5000.0,
    "thermocycler": 100.0,
    "fan": 2000.0,
    "slider": 1000.0,
    "bearing": 2000.0,
    "gearbox": 2000.0,
    "plate_handler": 100.0,
    "other": 100.0,
}


class RegimeContextNormalizer:
    """Fit-on-train-only normalizer for controller `duty_cycle_or_rpm` setpoints."""

    def __init__(self) -> None:
        self.scale_by_machine_type_: Dict[str, float] = {}
        self.global_scale_: float = 100.0
        self.fitted_: bool = False

    def fit(self, windows: Sequence[Union[RedactedAcousticWindow, AlignedFeatureWindow]]) -> "RegimeContextNormalizer":
        if not windows:
            raise ValueError("Cannot fit RegimeContextNormalizer on empty window sequence")
        by_type: Dict[str, List[float]] = {}
        all_vals: List[float] = []
        for w in windows:
            val = abs(float(w.duty_cycle_or_rpm))
            all_vals.append(val)
            by_type.setdefault(w.machine_type, []).append(val)
        p95_global = float(np.percentile(all_vals, 95)) if all_vals else 100.0
        self.global_scale_ = p95_global if p95_global > 1e-6 else 1.0
        self.scale_by_machine_type_ = {}
        for mtype, vals in by_type.items():
            sc = float(np.percentile(vals, 95))
            self.scale_by_machine_type_[mtype] = sc if sc > 1e-6 else self.global_scale_
        self.fitted_ = True
        return self

    def normalize_value(self, machine_type: str, duty_cycle_or_rpm: float) -> float:
        norm_type = normalize_machine_type(machine_type)
        if self.fitted_:
            scale = self.scale_by_machine_type_.get(norm_type, self.global_scale_)
        else:
            scale = _NOMINAL_REGIME_SCALES.get(norm_type, 100.0)
        return float(duty_cycle_or_rpm) / float(scale)

    def build_context_vector(
        self,
        machine_type: str,
        duty_cycle_or_rpm: float,
        *,
        is_active: bool,
    ) -> Tuple[np.ndarray, float]:
        norm_duty = self.normalize_value(machine_type, duty_cycle_or_rpm)
        onehot = machine_type_one_hot(machine_type)
        tail = np.array([norm_duty, 1.0 if is_active else 0.0], dtype=np.float32)
        return np.concatenate([onehot, tail]).astype(np.float32), norm_duty

    def transform(self, windows: Sequence[AlignedFeatureWindow]) -> List[AlignedFeatureWindow]:
        """Re-apply train-fitted regime normalization onto `AlignedFeatureWindow` records without leakage."""
        if not self.fitted_:
            raise RuntimeError("RegimeContextNormalizer must be fit() on train windows before transform()")
        updated: List[AlignedFeatureWindow] = []
        ctx_dim = len(CANONICAL_MACHINE_TYPES) + 2
        for w in windows:
            is_active = bool(w.active_events) or abs(w.duty_cycle_or_rpm) > 1e-9
            regime_vec, norm_duty = self.build_context_vector(
                w.machine_type,
                w.duty_cycle_or_rpm,
                is_active=is_active,
            )
            base_mel = w.conditioned_mel[:, :-ctx_dim]
            tiled_ctx = np.broadcast_to(regime_vec[None, :], (base_mel.shape[0], ctx_dim))
            updated.append(
                AlignedFeatureWindow(
                    window_index=w.window_index,
                    window_start_s=w.window_start_s,
                    window_end_s=w.window_end_s,
                    sample_rate_hz=w.sample_rate_hz,
                    machine_id=w.machine_id,
                    machine_type=w.machine_type,
                    domain=w.domain,
                    license=w.license,
                    duty_cycle_or_rpm=w.duty_cycle_or_rpm,
                    normalized_duty_or_rpm=norm_duty,
                    fault_flag=w.fault_flag,
                    fault_regime=w.fault_regime,
                    active_events=w.active_events,
                    was_redacted=w.was_redacted,
                    redacted_duration_s=w.redacted_duration_s,
                    speech_band_dropped=w.speech_band_dropped,
                    raw_audio_kept=w.raw_audio_kept,
                    raw_audio_saved=w.raw_audio_saved,
                    retained_bands_hz=w.retained_bands_hz,
                    acoustic_features=w.acoustic_features,
                    regime_context=regime_vec,
                    features=np.concatenate([w.acoustic_features, regime_vec]).astype(np.float32),
                    conditioned_mel=np.concatenate([base_mel, tiled_ctx], axis=1).astype(np.float32),
                )
            )
        return updated


def extract_regime_conditioned_features(
    redacted_windows: Sequence[RedactedAcousticWindow],
    *,
    drop_speech_band: bool = True,
    pooling: str = "mean",
    normalizer: Optional[RegimeContextNormalizer] = None,
) -> List[AlignedFeatureWindow]:
    """Extract `acoustic/features.py` log-mel features + controller regime context AFTER redaction."""
    ctx_norm = normalizer if normalizer is not None else RegimeContextNormalizer()
    out: List[AlignedFeatureWindow] = []

    for win in redacted_windows:
        if not isinstance(win, RedactedAcousticWindow) or not win.redaction_applied:
            raise ValueError(
                "Security/Privacy violation: extract_regime_conditioned_features requires windows "
                "produced by VoiceRedactionGate (redaction_applied=True)"
            )
        if win.sample_rate_hz != SR:
            from scipy.signal import resample_poly

            g = math.gcd(SR, win.sample_rate_hz)
            wav_16k = resample_poly(win.waveform, SR // g, win.sample_rate_hz // g).astype(np.float32)
        else:
            wav_16k = np.asarray(win.waveform, dtype=np.float32)

        mel = log_mel(wav_16k, drop_speech_band=drop_speech_band)
        ac_vec = clip_vector(mel, pooling=pooling).astype(np.float32)

        is_active = bool(win.active_events) or abs(win.duty_cycle_or_rpm) > 1e-9
        regime_vec, norm_duty = ctx_norm.build_context_vector(
            win.machine_type,
            win.duty_cycle_or_rpm,
            is_active=is_active,
        )
        full_vec = np.concatenate([ac_vec, regime_vec]).astype(np.float32)
        tiled_ctx = np.broadcast_to(regime_vec[None, :], (mel.shape[0], regime_vec.shape[0]))
        cond_mel = np.concatenate([mel, tiled_ctx], axis=1).astype(np.float32)
        ret_bands = retained_mel_bands_hz(drop_speech_band=drop_speech_band, sr=SR)

        out.append(
            AlignedFeatureWindow(
                window_index=win.window_index,
                window_start_s=win.window_start_s,
                window_end_s=win.window_end_s,
                sample_rate_hz=SR,
                machine_id=win.machine_id,
                machine_type=win.machine_type,
                domain=win.domain,
                license=win.license,
                duty_cycle_or_rpm=win.duty_cycle_or_rpm,
                normalized_duty_or_rpm=norm_duty,
                fault_flag=win.fault_flag,
                fault_regime=win.fault_regime,
                active_events=win.active_events,
                was_redacted=win.was_redacted,
                redacted_duration_s=win.redacted_duration_s,
                speech_band_dropped=bool(drop_speech_band),
                raw_audio_kept=False,
                raw_audio_saved=False,
                retained_bands_hz=ret_bands,
                acoustic_features=ac_vec,
                regime_context=regime_vec,
                features=full_vec,
                conditioned_mel=cond_mel,
            )
        )
    return out


@dataclass(frozen=True)
class MachineDisjointSplit:
    """Container for `machine_id`-disjoint `train` / `val` / `test` splits."""

    train: List[Any]
    val: List[Any]
    test: List[Any]
    train_machine_ids: Tuple[str, ...]
    val_machine_ids: Tuple[str, ...]
    test_machine_ids: Tuple[str, ...]

    def __getitem__(self, split_name: str) -> List[Any]:
        if split_name == "train":
            return self.train
        if split_name == "val":
            return self.val
        if split_name == "test":
            return self.test
        raise KeyError(f"Unknown split {split_name!r}; expected 'train', 'val', or 'test'")

    def summary(self) -> Dict[str, Any]:
        return {
            "n_train": len(self.train),
            "n_val": len(self.val),
            "n_test": len(self.test),
            "train_machine_ids": list(self.train_machine_ids),
            "val_machine_ids": list(self.val_machine_ids),
            "test_machine_ids": list(self.test_machine_ids),
        }


def _item_attr(item: Any, field_name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(field_name, default)
    return getattr(item, field_name, default)


def split_by_machine_id(
    items: Sequence[TItem],
    *,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    test_ratio: float = 0.2,
    holdout_target_domain: bool = True,
    holdout_fault_regimes: Optional[Sequence[str]] = None,
    seed: int = 0,
) -> MachineDisjointSplit:
    """Partition items into `train`, `val`, and `test` with ZERO `machine_id` overlap.

    Optionally routes target-domain machines (`domain == "target"`) and machines exhibiting
    held-out `holdout_fault_regimes` strictly into `test` for honest OOD anomaly evaluation.
    Raises `ValueError` whenever a disjoint non-empty split cannot be satisfied.
    """
    if not items:
        raise ValueError("Cannot split an empty sequence of items")
    if train_ratio <= 0.0 or val_ratio < 0.0 or test_ratio <= 0.0:
        raise ValueError(
            f"Invalid split ratios ({train_ratio}, {val_ratio}, {test_ratio}); "
            "train_ratio and test_ratio must be > 0 and val_ratio >= 0"
        )
    total_ratio = float(train_ratio + val_ratio + test_ratio)
    tr_r = float(train_ratio) / total_ratio
    va_r = float(val_ratio) / total_ratio

    by_machine: Dict[str, List[TItem]] = {}
    for it in items:
        mid = _item_attr(it, "machine_id")
        if not isinstance(mid, str) or not mid.strip():
            raise ValueError(f"Every item in split_by_machine_id must define a non-empty machine_id: {it!r}")
        by_machine.setdefault(mid.strip(), []).append(it)

    all_mids = sorted(by_machine.keys())
    need_val = va_r > 0.0
    min_machines = 3 if need_val else 2
    if len(all_mids) < min_machines:
        raise ValueError(
            f"Disjoint split across {'train/val/test' if need_val else 'train/test'} requires at least "
            f"{min_machines} distinct machine_ids, but only {len(all_mids)} found: {all_mids}"
        )

    heldout_regimes_set = {str(r).strip().lower() for r in (holdout_fault_regimes or ()) if str(r).strip()}
    forced_test_mids: List[str] = []
    pool_mids: List[str] = []

    for mid in all_mids:
        grp = by_machine[mid]
        has_target = holdout_target_domain and any(
            str(_item_attr(x, "domain", "source")).strip().lower() == "target" for x in grp
        )
        has_unseen_regime = bool(heldout_regimes_set) and any(
            str(_item_attr(x, "fault_regime", "")).strip().lower() in heldout_regimes_set for x in grp
        )
        if has_target or has_unseen_regime:
            forced_test_mids.append(mid)
        else:
            pool_mids.append(mid)

    min_pool_needed = 2 if need_val else 1
    if len(pool_mids) < min_pool_needed:
        raise ValueError(
            f"Holdout constraints forced {len(forced_test_mids)} of {len(all_mids)} machine_ids into test, "
            f"leaving {len(pool_mids)} machine(s) for {'train/val' if need_val else 'train'} "
            f"(minimum {min_pool_needed} required for disjoint split)"
        )

    rng = np.random.default_rng(seed)
    shuffled_pool = [pool_mids[int(i)] for i in rng.permutation(len(pool_mids))]

    test_mids: List[str] = list(forced_test_mids)
    if not test_mids:
        n_test = max(1, int(round(len(all_mids) * (1.0 - tr_r - va_r))))
        max_allowable_test = len(shuffled_pool) - min_pool_needed
        n_test = min(n_test, max_allowable_test)
        test_mids.extend(shuffled_pool[-n_test:])
        shuffled_pool = shuffled_pool[:-n_test]

    if need_val:
        denom = tr_r + va_r
        n_val = max(1, int(round(len(shuffled_pool) * (va_r / denom))))
        n_val = min(n_val, len(shuffled_pool) - 1)
        val_mids = shuffled_pool[-n_val:]
        train_mids = shuffled_pool[:-n_val]
    else:
        val_mids = []
        train_mids = shuffled_pool

    train_set, val_set, test_set = set(train_mids), set(val_mids), set(test_mids)
    if (train_set & val_set) or (train_set & test_set) or (val_set & test_set):
        raise AssertionError("Internal error: machine_id overlap detected across splits")
    if not train_set or not test_set or (need_val and not val_set):
        raise ValueError("Disjoint split resulted in an empty required partition")

    train_items = [it for mid in sorted(train_set) for it in by_machine[mid]]
    val_items = [it for mid in sorted(val_set) for it in by_machine[mid]]
    test_items = [it for mid in sorted(test_set) for it in by_machine[mid]]

    return MachineDisjointSplit(
        train=train_items,
        val=val_items,
        test=test_items,
        train_machine_ids=tuple(sorted(train_set)),
        val_machine_ids=tuple(sorted(val_set)),
        test_machine_ids=tuple(sorted(test_set)),
    )


class InstrumentLogAcousticPipeline:
    """End-to-end causal controller-log alignment, voice redaction, and feature pipeline."""

    def __init__(
        self,
        *,
        sample_rate_hz: int = SR,
        window_s: float = 2.0,
        hop_s: float = 0.5,
        redaction_mode: RedactionMode = "drop",
        enable_spectral_vad_fallback: bool = True,
        drop_speech_band: bool = True,
        commercial_only: bool = False,
        pooling: str = "mean",
    ) -> None:
        self.aligner = CausalAcousticWindowAligner(
            sample_rate_hz=sample_rate_hz,
            window_s=window_s,
            hop_s=hop_s,
            commercial_only=commercial_only,
        )
        self.redaction_gate = VoiceRedactionGate(
            mode=redaction_mode,
            enable_spectral_vad_fallback=enable_spectral_vad_fallback,
        )
        self.drop_speech_band = bool(drop_speech_band)
        self.commercial_only = bool(commercial_only)
        self.pooling = str(pooling)
        self.normalizer = RegimeContextNormalizer()

    def process_stream(
        self,
        waveform: np.ndarray,
        events: Sequence[InstrumentControllerEvent],
        *,
        machine_id: Optional[str] = None,
        stream_start_s: float = 0.0,
        speech_intervals_s: Optional[Sequence[Tuple[float, float]]] = None,
        fit_normalizer: bool = False,
    ) -> Tuple[List[AlignedFeatureWindow], VoiceRedactionAuditReport]:
        aligned = self.aligner.align(
            waveform,
            events,
            machine_id=machine_id,
            stream_start_s=stream_start_s,
        )
        redacted, audit = self.redaction_gate.redact(aligned, speech_intervals_s=speech_intervals_s)
        if fit_normalizer and redacted:
            self.normalizer.fit(redacted)
        feat_windows = extract_regime_conditioned_features(
            redacted,
            drop_speech_band=self.drop_speech_band,
            pooling=self.pooling,
            normalizer=self.normalizer,
        )
        return feat_windows, audit


def _build_synthetic_demo_run() -> Tuple[List[Tuple[str, np.ndarray, List[InstrumentControllerEvent]]], List[Tuple[float, float]]]:
    rng = np.random.default_rng(20261204)
    duration_s = 4.0
    t = np.arange(int(SR * duration_s)) / float(SR)
    streams: List[Tuple[str, np.ndarray, List[InstrumentControllerEvent]]] = []
    specs = [
        ("valve_section_00_source", "valve", "source", False, 60.0),
        ("pump_section_01_source", "pump", "source", False, 1200.0),
        ("centrifuge_section_02_source", "centrifuge", "source", False, 3000.0),
        ("valve_section_03_target", "valve", "target", True, 90.0),
    ]
    for idx, (mid, mtype, dom, is_fault, duty) in enumerate(specs):
        wav = 0.25 * np.sin(2.0 * np.pi * (110.0 + 15.0 * idx) * t) + 0.01 * rng.standard_normal(t.size)
        if is_fault:
            fault_mask = t >= 2.0
            wav[fault_mask] += 0.35 * np.sin(2.0 * np.pi * 5100.0 * t[fault_mask])
        if idx == 0:
            sp_mask = (t >= 0.5) & (t < 1.2)
            wav[sp_mask] += 0.40 * np.sin(2.0 * np.pi * 950.0 * t[sp_mask])
        evs = [
            InstrumentControllerEvent(
                timestamp_s=0.0,
                duration_s=2.0,
                machine_id=mid,
                machine_type=mtype,
                controller_event="steady_run",
                duty_cycle_or_rpm=duty,
                fault_flag=False,
                license="CC-BY-4.0",
                domain=dom,
            ),
            InstrumentControllerEvent(
                timestamp_s=2.0,
                duration_s=2.0,
                machine_id=mid,
                machine_type=mtype,
                controller_event="fault_burst" if is_fault else "steady_run",
                duty_cycle_or_rpm=duty * (1.25 if is_fault else 1.0),
                fault_flag=is_fault,
                fault_regime="cavitation" if is_fault else "normal",
                license="CC-BY-4.0",
                domain=dom,
            ),
        ]
        streams.append((mid, wav.astype(np.float32), evs))
    return streams, [(0.5, 1.2)]


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", type=Path, default=None, help="Controller/telemetry log file (.csv/.tsv/.jsonl/.json)")
    ap.add_argument(
        "--schema",
        choices=["auto", "dcase2023", "bluesky", "plateshuttle", "canonical"],
        default="auto",
        help="Instrument log schema (auto-detected by default)",
    )
    ap.add_argument("--wav", type=Path, default=None, help="16 kHz WAV file to align against --log")
    ap.add_argument("--machine-id", default=None, help="Explicit machine_id filter when aligning --wav")
    ap.add_argument("--license", default=None, help="Explicit SPDX license override")
    ap.add_argument("--commercial-only", action="store_true", help="Block non-commercial licenses fail-closed")
    ap.add_argument("--window-s", type=float, default=2.0, help="Causal acoustic window length in seconds")
    ap.add_argument("--hop-s", type=float, default=0.5, help="Causal acoustic hop length in seconds")
    ap.add_argument("--redaction-mode", choices=["drop", "mask"], default="drop", help="VoiceRedactionGate mode")
    ap.add_argument(
        "--speech-intervals",
        default="",
        help="Optional explicit VAD speech intervals, e.g. '0.5:1.5,3.0:3.8'",
    )
    ap.add_argument("--disable-spectral-vad", action="store_true", help="Disable spectral voice-band fallback")
    ap.add_argument("--keep-speech-band", action="store_true", help="Retain [300, 3400] Hz in log-mel features")
    ap.add_argument("--resample", action="store_true", help="Resample WAV >= 16 kHz down to 16 kHz")
    ap.add_argument("--synth-demo", action="store_true", help="Run self-contained synthetic 4-machine pipeline check")
    ap.add_argument("--out-json", type=Path, default=None, help="Write pipeline alignment & redaction report JSON")
    ap.add_argument("--out-npz", type=Path, default=None, help="Save privacy-safe feature matrix (.npz, no raw audio)")
    args = ap.parse_args(argv)

    try:
        pipeline = InstrumentLogAcousticPipeline(
            sample_rate_hz=SR,
            window_s=args.window_s,
            hop_s=args.hop_s,
            redaction_mode=args.redaction_mode,
            enable_spectral_vad_fallback=not args.disable_spectral_vad,
            drop_speech_band=not args.keep_speech_band,
            commercial_only=args.commercial_only,
        )
        explicit_vad = _parse_vad_intervals(args.speech_intervals)

        if args.synth_demo:
            streams, demo_vad = _build_synthetic_demo_run()
            all_windows: List[AlignedFeatureWindow] = []
            audits: List[Dict[str, Any]] = []
            for idx, (mid, wav, evs) in enumerate(streams):
                vad_arg = explicit_vad if explicit_vad else (demo_vad if idx == 0 else ())
                wins, audit = pipeline.process_stream(
                    wav,
                    evs,
                    machine_id=mid,
                    speech_intervals_s=vad_arg,
                    fit_normalizer=(idx == 0),
                )
                all_windows.extend(wins)
                audits.append({"machine_id": mid, **audit.to_dict()})
            split = split_by_machine_id(all_windows)
            report: Dict[str, Any] = {
                "schema": PIPELINE_SCHEMA,
                "mode": "synth_demo",
                "total_feature_windows": len(all_windows),
                "audits": audits,
                "split": split.summary(),
                "windows": [w.to_metadata_dict() for w in all_windows],
            }
        else:
            if args.log is None:
                raise ValueError("Provide --log <path> (and optional --wav <path>) or pass --synth-demo")
            events = ingest_instrument_logs(
                args.log,
                schema=args.schema,  # type: ignore[arg-type]
                license=args.license,
                commercial_only=args.commercial_only,
            )
            if args.wav is not None:
                wav, _ = load_wav_info(args.wav, target_sr=SR, resample=args.resample, min_source_sr=SR)
                all_windows, audit = pipeline.process_stream(
                    wav,
                    events,
                    machine_id=args.machine_id,
                    speech_intervals_s=explicit_vad,
                    fit_normalizer=True,
                )
                report = {
                    "schema": PIPELINE_SCHEMA,
                    "log_path": str(args.log),
                    "wav_path": str(args.wav),
                    "ingested_events": len(events),
                    "audit": audit.to_dict(),
                    "windows": [w.to_metadata_dict() for w in all_windows],
                }
            else:
                all_windows = []
                unique_mids = sorted({e.machine_id for e in events})
                split_info = (
                    split_by_machine_id(events).summary() if len(unique_mids) >= 3 else {"machine_ids": unique_mids}
                )
                report = {
                    "schema": PIPELINE_SCHEMA,
                    "log_path": str(args.log),
                    "ingested_events": len(events),
                    "split": split_info,
                    "events": [e.to_dict() for e in events],
                }

        if args.out_npz is not None and all_windows:
            args.out_npz.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                args.out_npz,
                features=np.stack([w.features for w in all_windows]),
                fault_flags=np.array([w.fault_flag for w in all_windows], dtype=bool),
                duty_cycle_or_rpm=np.array([w.duty_cycle_or_rpm for w in all_windows], dtype=np.float32),
            )
            report["features_npz"] = str(args.out_npz)

        out_text = json.dumps(report, indent=2, sort_keys=True)
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(out_text + "\n", encoding="utf-8")
        print(out_text)
        return 0
    except (FileNotFoundError, ValueError, PermissionError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
