"""Read-only, bounded-memory audit for Prophesee Gen1 recordings.

Dataset files are opened read-only. Reports are written only to explicitly
requested output paths; the CLI rejects report paths inside any scanned root.
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "core"))
from event_parser import PropheseeGen1Reader  # noqa: E402


SPLIT_ALIASES = {
    "train": "train", "training": "train",
    "val": "validation", "valid": "validation", "validation": "validation", "dev": "validation",
    "test": "test", "testing": "test",
}
REQUIRED_FIELDS = {"x", "y", "w", "h", "class_id"}
ANN_CHUNK_ROWS = 250_000


def _err(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _status(errors: Sequence[str], inaccessible: bool, inspected: bool) -> str:
    if not inspected:
        return "uninspected"
    if inaccessible:
        return "inaccessible"
    return "invalid" if errors else "successfully_validated"


def _split(path: Path) -> str:
    for component in reversed(path.parts[:-1]):
        value = SPLIT_ALIASES.get(component.casefold())
        if value:
            return value
    return "unassigned"


def _rec_id(path: Path, suffix: str) -> str:
    return path.name[:-len(suffix)]


def _event_file(path: Path, reader: PropheseeGen1Reader, chunk_records: int) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "path": str(path), "status": "uninspected", "event_count": None,
        "timestamp_range": None, "x_range": None, "y_range": None,
        "polarity_counts": {}, "chunks_read": 0, "errors": [],
    }
    try:
        header = reader.parse_header(str(path))
    except OSError as exc:
        out["status"] = "inaccessible"
        out["errors"].append(_err(exc))
        return out
    except Exception as exc:
        out["status"] = "invalid"
        out["errors"].append(_err(exc))
        return out

    out["header"] = {
        "event_type": int(header["event_type"]), "event_size_bytes": int(header["event_size"]),
        "sensor_width": int(header["width"]), "sensor_height": int(header["height"]),
        "data_start_offset": int(header["data_start_offset"]), "file_size_bytes": int(header["file_size"]),
    }
    if int(header["width"]) <= 0 or int(header["height"]) <= 0:
        out["errors"].append("sensor width and height must be positive")
    if int(header["event_type"]) != 0:
        out["errors"].append(f"unsupported event_type={header['event_type']}; expected 0")
    data_bytes = int(header["file_size"] - header["data_start_offset"])
    record_size = int(header["event_size"])
    if record_size != reader.EXPECTED_EVENT_SIZE:
        out["status"] = "invalid"
        out["errors"].append(f"event_size={record_size}; expected {reader.EXPECTED_EVENT_SIZE}")
        return out
    remainder = data_bytes % record_size
    out["trailing_payload_bytes"] = remainder
    if remainder:
        out["errors"].append(f"payload has {remainder} trailing byte(s), not a full event record")
    expected_count = data_bytes // record_size
    out["event_count"] = expected_count
    if expected_count == 0:
        out["errors"].append("event stream is empty")

    previous_t: Optional[int] = None
    t_min: Optional[int] = None
    t_max: Optional[int] = None
    x_min: Optional[int] = None
    x_max: Optional[int] = None
    y_min: Optional[int] = None
    y_max: Optional[int] = None
    p_counts: Counter[int] = Counter()
    x_oob = y_oob = p_bad = reserved_nonzero = timestamp_violations = decoded_count = 0
    try:
        with path.open("rb") as stream:
            stream.seek(int(header["data_start_offset"]))
            while True:
                raw = np.fromfile(stream, dtype=reader.EVENT_RECORD_DTYPE, count=chunk_records)
                if raw.size == 0:
                    break
                out["chunks_read"] += 1
                ts = raw["t"]
                packed = raw["_"]
                xs = packed & reader.X_MASK
                ys = (packed >> reader.Y_SHIFT) & reader.Y_MASK
                ps = (packed >> reader.P_SHIFT) & reader.P_MASK
                if previous_t is not None and int(ts[0]) < previous_t:
                    timestamp_violations += 1
                timestamp_violations += int(np.count_nonzero(ts[1:] < ts[:-1]))
                previous_t = int(ts[-1])
                t_min = int(ts[0]) if t_min is None else min(t_min, int(ts.min()))
                t_max = int(ts[-1]) if t_max is None else max(t_max, int(ts.max()))
                x_min = int(xs.min()) if x_min is None else min(x_min, int(xs.min()))
                x_max = int(xs.max()) if x_max is None else max(x_max, int(xs.max()))
                y_min = int(ys.min()) if y_min is None else min(y_min, int(ys.min()))
                y_max = int(ys.max()) if y_max is None else max(y_max, int(ys.max()))
                x_oob += int(np.count_nonzero(xs >= int(header["width"])))
                y_oob += int(np.count_nonzero(ys >= int(header["height"])))
                p_bad += int(np.count_nonzero((ps != 0) & (ps != 1)))
                reserved_nonzero += int(np.count_nonzero(packed & 0xE0000000))
                values, counts = np.unique(ps, return_counts=True)
                for value, count in zip(values.tolist(), counts.tolist()):
                    p_counts[int(value)] += int(count)
                decoded_count += int(raw.size)
        if decoded_count != expected_count:
            out["errors"].append(f"decoded {decoded_count} records, payload arithmetic expected {expected_count}")
        out["timestamp_range"] = [t_min, t_max] if decoded_count else None
        out["x_range"] = [x_min, x_max] if decoded_count else None
        out["y_range"] = [y_min, y_max] if decoded_count else None
        out["polarity_counts"] = {str(k): int(v) for k, v in sorted(p_counts.items())}
        out["checks"] = {
            "timestamp_order_violations": timestamp_violations,
            "x_out_of_range_events": x_oob, "y_out_of_range_events": y_oob,
            "invalid_polarity_events": p_bad, "reserved_bits_nonzero_events": reserved_nonzero,
            "complete_stream_decoded": decoded_count == expected_count and remainder == 0,
        }
        for key, count in (("timestamp ordering", timestamp_violations), ("x range", x_oob),
                           ("y range", y_oob), ("polarity", p_bad), ("reserved bits", reserved_nonzero)):
            if count:
                out["errors"].append(f"{key}: {count} event(s) failed the check")
        out["status"] = "invalid" if out["errors"] else "successfully_validated"
    except OSError as exc:
        out["status"] = "inaccessible"
        out["errors"].append(_err(exc))
    except Exception as exc:
        out["status"] = "invalid"
        out["errors"].append(_err(exc))
    return out


def _annotation_file(path: Path, num_classes: int, sensor: Optional[Tuple[int, int]],
                     event_range: Optional[Tuple[int, int]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "path": str(path), "status": "uninspected", "annotation_count": None,
        "timestamp_range": None, "class_distribution": {}, "errors": [],
        "box_extent_counts": {"fully_inside": 0, "partially_visible_outside": 0, "wholly_outside": 0,
                              "uncheckable_geometry": 0},
    }
    try:
        arr = np.load(str(path), mmap_mode="r", allow_pickle=False)
    except OSError as exc:
        out["status"] = "inaccessible"
        out["errors"].append(_err(exc))
        return out
    except Exception as exc:
        out["status"] = "invalid"
        out["errors"].append(_err(exc))
        return out

    out["annotation_count"] = int(arr.shape[0]) if arr.ndim else 1
    out["shape"] = list(arr.shape)
    out["dtype"] = str(arr.dtype)
    if arr.ndim != 1:
        out["errors"].append(f"annotation array must be one-dimensional; got ndim={arr.ndim}")
        out["status"] = "invalid"
        return out
    if arr.dtype.names is None:
        out["errors"].append("annotation array is not structured")
        out["status"] = "invalid"
        return out
    fields = list(arr.dtype.names)
    out["fields"] = fields
    missing = sorted(REQUIRED_FIELDS - set(fields))
    if missing:
        out["errors"].append("missing required fields: " + ", ".join(missing))
    ts_field = "t" if "t" in fields else ("ts" if "ts" in fields else None)
    out["timestamp_field"] = ts_field
    scalar_fields = REQUIRED_FIELDS | ({ts_field} if ts_field else set())
    nonscalar = [name for name in scalar_fields if name in fields and arr.dtype.fields[name][0].shape]
    if nonscalar:
        out["errors"].extend(
            f"field {name} must be scalar; got subarray shape {arr.dtype.fields[name][0].shape}"
            for name in nonscalar
        )
        out["status"] = "invalid"
        return out
    class_counts: Counter[str] = Counter()
    total = int(len(arr))
    nonfinite = {name: 0 for name in ("x", "y", "w", "h")}
    nonpositive_dimensions = 0
    nonintegral_class = 0
    out_of_range_class = 0
    nonintegral_timestamp = 0
    ts_min: Optional[int] = None
    ts_max: Optional[int] = None
    raw_in_range = raw_before = raw_after = shifted_in_range = 0
    width, height = sensor if sensor is not None else (None, None)
    for start in range(0, total, ANN_CHUNK_ROWS):
        stop = min(total, start + ANN_CHUNK_ROWS)
        chunk = arr[start:stop]
        cols: Dict[str, np.ndarray] = {}
        for name in ("x", "y", "w", "h"):
            if name not in fields:
                continue
            col = np.asarray(chunk[name])
            if col.dtype.kind not in "iuf":
                out["errors"].append(f"field {name} is non-numeric (dtype {col.dtype})")
                continue
            if col.dtype.kind == "f":
                finite = np.isfinite(col)
                nonfinite[name] += int(np.count_nonzero(~finite))
                col = col.astype(np.float64, copy=False)
            else:
                finite = np.ones(col.shape, dtype=bool)
                col = col.astype(np.float64, copy=False)
            cols[name] = col
        if "w" in cols and "h" in cols:
            valid_dims = np.isfinite(cols["w"]) & np.isfinite(cols["h"])
            bad_dim = valid_dims & ((cols["w"] <= 0) | (cols["h"] <= 0))
            nonpositive_dimensions += int(np.count_nonzero(bad_dim))
        if "class_id" in fields:
            cls = np.asarray(chunk["class_id"])
            if cls.dtype.kind not in "iuf":
                out["errors"].append(f"field class_id is non-numeric (dtype {cls.dtype})")
            else:
                finite_cls = np.isfinite(cls) if cls.dtype.kind == "f" else np.ones(cls.shape, dtype=bool)
                integral_cls = finite_cls & (cls == np.floor(cls)) if cls.dtype.kind == "f" else finite_cls
                nonintegral_class += int(np.count_nonzero(~integral_cls))
                out_of_range_class += int(np.count_nonzero(integral_cls & ((cls < 0) | (cls >= num_classes))))
                vals, counts = np.unique(cls, return_counts=True)
                for value, count in zip(vals.tolist(), counts.tolist()):
                    class_counts[str(value)] += int(count)
        if width is not None and all(k in cols for k in ("x", "y", "w", "h")):
            finite_geo = np.logical_and.reduce([np.isfinite(cols[k]) for k in ("x", "y", "w", "h")])
            positive = (cols["w"] > 0) & (cols["h"] > 0)
            eligible = finite_geo & positive
            x0, y0, x1, y1 = cols["x"], cols["y"], cols["x"] + cols["w"], cols["y"] + cols["h"]
            inside = eligible & (x0 >= 0) & (y0 >= 0) & (x1 <= width) & (y1 <= height)
            intersects = eligible & (np.maximum(x0, 0) < np.minimum(x1, width)) & (np.maximum(y0, 0) < np.minimum(y1, height))
            partial = eligible & ~inside & intersects
            outside = eligible & ~intersects
            out["box_extent_counts"]["fully_inside"] += int(np.count_nonzero(inside))
            out["box_extent_counts"]["partially_visible_outside"] += int(np.count_nonzero(partial))
            out["box_extent_counts"]["wholly_outside"] += int(np.count_nonzero(outside))
            out["box_extent_counts"]["uncheckable_geometry"] += int(np.count_nonzero(~eligible))
        elif all(k in fields for k in ("x", "y", "w", "h")):
            out["box_extent_counts"]["uncheckable_geometry"] += len(chunk)
        if ts_field:
            ts = np.asarray(chunk[ts_field])
            if ts.dtype.kind not in "iuf":
                out["errors"].append(f"timestamp field {ts_field} is non-numeric (dtype {ts.dtype})")
            elif ts.size:
                finite_ts = np.isfinite(ts) if ts.dtype.kind == "f" else np.ones(ts.shape, dtype=bool)
                if not bool(np.all(finite_ts)):
                    out["errors"].append("timestamp field contains non-finite values")
                if ts.dtype.kind == "f":
                    nonintegral_timestamp += int(np.count_nonzero(finite_ts & (ts != np.floor(ts))))
                if bool(np.any(finite_ts)):
                    good = ts[finite_ts]
                    cmin, cmax = int(good.min()), int(good.max())
                    ts_min = cmin if ts_min is None else min(ts_min, cmin)
                    ts_max = cmax if ts_max is None else max(ts_max, cmax)
                    if event_range is not None:
                        low, high = event_range
                        raw_in_range += int(np.count_nonzero((good >= low) & (good <= high)))
                        raw_before += int(np.count_nonzero(good < low))
                        raw_after += int(np.count_nonzero(good > high))
    out["class_distribution"] = dict(sorted(class_counts.items()))
    out["checks"] = {
        "nonfinite_coordinate_values": nonfinite,
        "nonpositive_dimension_rows": nonpositive_dimensions,
        "nonintegral_or_nonfinite_class_rows": nonintegral_class,
        "out_of_range_class_rows": out_of_range_class,
        "nonintegral_timestamp_rows": nonintegral_timestamp,
    }
    if any(nonfinite.values()):
        out["errors"].append("coordinate fields contain non-finite values")
    if nonpositive_dimensions:
        out["errors"].append("width/height contain non-positive values")
    if nonintegral_class:
        out["errors"].append("class_id contains non-integral or non-finite values")
    if out_of_range_class:
        out["errors"].append(f"class_id has {out_of_range_class} row(s) outside [0, {num_classes - 1}]")
    if nonintegral_timestamp:
        out["errors"].append(f"timestamp has {nonintegral_timestamp} non-integral row(s)")
    out["timestamp_range"] = [ts_min, ts_max] if ts_min is not None else None
    if ts_field and event_range is not None:
        fallback_condition = bool(ts_min is not None and ts_max is not None and
                                  (ts_max < event_range[0] or ts_min > event_range[1]))
        if fallback_condition and ts_min is not None and ts_min < event_range[0]:
            low, high = event_range
            upper = high - low
            if upper >= 0:
                for start in range(0, total, ANN_CHUNK_ROWS):
                    ts = np.asarray(arr[start:min(total, start + ANN_CHUNK_ROWS)][ts_field])
                    shifted_in_range += int(np.count_nonzero((ts >= 0) & (ts <= upper)))
        out["timestamp_alignment"] = {
            "status": "raw_overlap" if raw_in_range else (
                "possible_tmin_offset_match" if shifted_in_range and fallback_condition
                else "no_range_overlap"
            ),
            "event_range": [int(event_range[0]), int(event_range[1])],
            "annotation_raw_timestamp_range": out["timestamp_range"],
            "annotation_rows_in_raw_event_range": raw_in_range,
            "annotation_rows_before_event_range": raw_before,
            "annotation_rows_after_event_range": raw_after,
            "pipeline_tmin_fallback_condition_met": fallback_condition,
            "diagnostic_rows_in_range_if_pipeline_fallback_were_applied": shifted_in_range,
            "timestamp_shift_applied": False,
        }
    elif not ts_field:
        out["timestamp_alignment"] = {"status": "unavailable", "reason": "no t/ts field"}
    out["status"] = "invalid" if out["errors"] else "successfully_validated"
    return out


def _annotation_alignment(annotation: Dict[str, Any], event: Dict[str, Any]) -> Dict[str, Any]:
    field = annotation.get("timestamp_field")
    ann_range = annotation.get("timestamp_range")
    event_range = event.get("timestamp_range")
    if not field or ann_range is None or event_range is None:
        return {"status": "unavailable", "reason": "timestamp field or readable range unavailable"}
    # Exact per-row raw overlap counts are calculated by the main annotation scan below.
    return {
        "status": "range_comparison_only",
        "annotation_timestamp_field": field,
        "annotation_range_raw": ann_range,
        "event_range": event_range,
        "raw_ranges_overlap": not (ann_range[1] < event_range[0] or ann_range[0] > event_range[1]),
        "timestamp_shift_applied": False,
    }


def _walk(root: Path) -> Tuple[List[Path], List[str]]:
    files: List[Path] = []
    errors: List[str] = []
    def onerror(exc: OSError) -> None:
        location = getattr(exc, "filename", None)
        errors.append(f"{location or root}: {_err(exc)}")
    for current, dirs, names in os.walk(root, followlinks=False, onerror=onerror):
        dirs.sort()
        files.extend(Path(current) / name for name in sorted(names))
    return files, errors


def _audit_root(dataset_root: Path, num_classes: int, chunk_records: int) -> Dict[str, Any]:
    files, scan_errors = _walk(dataset_root)
    dats = sorted(p for p in files if p.name.endswith("_td.dat"))
    nps = sorted(p for p in files if p.name.endswith("_bbox.npy"))
    by_ann = {p: p for p in nps}
    pairs: Dict[Path, Optional[Path]] = {}
    used: set[Path] = set()
    for dat in dats:
        ann = dat.with_name(_rec_id(dat, "_td.dat") + "_bbox.npy")
        pairs[dat] = by_ann.get(ann)
        if ann in by_ann:
            used.add(ann)
    reader = PropheseeGen1Reader()
    recordings = []
    ann_only = sorted(set(nps) - used)
    for dat in dats:
        event = _event_file(dat, reader, chunk_records)
        ann_path = pairs[dat]
        ann = None
        if ann_path:
            h = event.get("header", {})
            sensor = (h.get("sensor_width"), h.get("sensor_height")) if h else None
            event_range = tuple(event["timestamp_range"]) if event.get("timestamp_range") else None
            try:
                ann = _annotation_file(ann_path, num_classes, sensor, event_range)
            except Exception as exc:
                ann = {
                    "path": str(ann_path), "status": "inaccessible" if isinstance(exc, OSError) else "invalid",
                    "annotation_count": None, "class_distribution": {}, "timestamp_range": None,
                    "box_extent_counts": {}, "errors": [_err(exc)],
                }
        errors = list(event.get("errors", []))
        inaccessible = event["status"] == "inaccessible"
        if ann is None:
            errors.append("matching annotation file not found")
        else:
            errors.extend(ann.get("errors", []))
            inaccessible = inaccessible or ann["status"] == "inaccessible"
        status = _status(errors, inaccessible, True)
        recordings.append({
            "recording_id": _rec_id(dat, "_td.dat"), "split": _split(dat),
            "event_file": event, "annotation_file": ann, "status": status,
            "errors": errors,
        })
    for ann_path in ann_only:
        try:
            ann = _annotation_file(ann_path, num_classes, None, None)
        except Exception as exc:
            ann = {
                "path": str(ann_path), "status": "inaccessible" if isinstance(exc, OSError) else "invalid",
                "annotation_count": None, "class_distribution": {}, "timestamp_range": None,
                "box_extent_counts": {}, "errors": [_err(exc)],
            }
        recordings.append({
            "recording_id": _rec_id(ann_path, "_bbox.npy"), "split": _split(ann_path),
            "event_file": None, "annotation_file": ann, "status": "invalid",
            "errors": ["annotation has no matching event file"] + ann.get("errors", []),
        })
    split_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for rec in recordings:
        s = split_stats[rec["split"]]
        s["recordings"] += 1
        s[rec["status"]] += 1
        if rec["event_file"]:
            s["event_files"] += 1
        if rec["annotation_file"]:
            s["annotation_files"] += 1
    return {
        "root": str(dataset_root), "directory_walk_complete": not scan_errors,
        "scan_errors": scan_errors,
        "summary": {
            "event_files": len(dats), "annotation_files": len(nps),
            "filename_pairs": sum(ann is not None for ann in pairs.values()),
            "events_missing_annotations": sum(ann is None for ann in pairs.values()),
            "annotations_missing_events": len(ann_only),
            "recording_status_counts": dict(Counter(rec["status"] for rec in recordings)),
        },
        "split_summary": {key: dict(value) for key, value in sorted(split_stats.items())},
        "recordings": recordings,
    }


def _discover(search_roots: Sequence[Path], dataset_root: Path) -> Dict[str, Any]:
    candidates: Dict[Path, Dict[str, Any]] = {}
    gaps: List[Dict[str, str]] = []
    seen_files: set[Path] = set()
    for root in search_roots:
        if not root.exists():
            gaps.append({"path": str(root), "error": "search root does not exist"})
            continue
        if not root.is_dir():
            gaps.append({"path": str(root), "error": "search root is not a directory"})
            continue
        files, errors = _walk(root)
        gaps.extend({"path": str(root), "error": error} for error in errors)
        dirs: Dict[Path, Counter[str]] = defaultdict(Counter)
        for path in files:
            if path in seen_files:
                continue
            seen_files.add(path)
            if path.name.endswith("_td.dat"):
                dirs[path.parent]["event_files"] += 1
            elif path.name.endswith("_bbox.npy"):
                dirs[path.parent]["annotation_files"] += 1
        for folder, counts in dirs.items():
            split = _split(folder / "x")
            if split not in {"train", "validation", "test"}:
                continue
            try:
                folder.relative_to(dataset_root)
                is_audited_root = True
            except ValueError:
                is_audited_root = False
            item = candidates.setdefault(folder, {
                "folder": str(folder), "split": split, "inside_dataset_root": is_audited_root,
                "status": "uninspected", "event_files": 0, "annotation_files": 0,
            })
            item["event_files"] += counts["event_files"]
            item["annotation_files"] += counts["annotation_files"]
    return {
        "search_roots": [str(p) for p in search_roots],
        "candidate_folders": [candidates[p] for p in sorted(candidates)],
        "search_gaps": gaps,
        "candidate_recordings_status": "uninspected; discovery scans names and directories only",
    }


def build_report(dataset_root: Path, search_roots: Sequence[Path], num_classes: int = 2,
                 chunk_records: int = 1_000_000) -> Dict[str, Any]:
    dataset_root = dataset_root.expanduser().resolve()
    if not dataset_root.is_dir():
        raise NotADirectoryError(f"dataset root is not a directory: {dataset_root}")
    return {
        "read_only": True,
        "validation_policy": {
            "num_classes": num_classes, "event_chunk_records": chunk_records,
            "timestamp_policy": "raw timestamps only; no shifting",
            "class_policy": "raw class IDs reported; no clamping",
            "box_policy": "original coordinates retained; partial and wholly outside boxes reported separately",
        },
        "dataset_audit": _audit_root(dataset_root, num_classes, chunk_records),
        "wider_drive_search": _discover(search_roots, dataset_root),
    }


def human_report(report: Dict[str, Any]) -> str:
    lines = ["Gen1 dataset audit", "==================", f"Dataset root: {report['dataset_audit']['root']}", ""]
    summary = report["dataset_audit"]["summary"]
    lines += ["Dataset summary:"]
    for key, value in summary.items():
        lines.append(f"  {key}: {value}")
    lines.append(f"  directory_walk_complete: {report['dataset_audit']['directory_walk_complete']}")
    for error in report["dataset_audit"]["scan_errors"]:
        lines.append(f"  SCAN ERROR: {error}")
    lines.append("")
    lines.append("Per recording:")
    for rec in report["dataset_audit"]["recordings"]:
        ev, ann = rec.get("event_file"), rec.get("annotation_file")
        lines.append(f"- {rec['split']}/{rec['recording_id']}: {rec['status']}")
        lines.append(f"    events={ev.get('event_count') if ev else 'missing'}; event_timestamps={ev.get('timestamp_range') if ev else None}")
        lines.append(f"    annotations={ann.get('annotation_count') if ann else 'missing'}; annotation_timestamps={ann.get('timestamp_range') if ann else None}")
        lines.append(f"    classes={ann.get('class_distribution') if ann else {}}; boxes={ann.get('box_extent_counts') if ann else {}}")
        if rec["errors"]:
            for error in rec["errors"]:
                lines.append(f"    ERROR: {error}")
    lines += ["", "Wider Drive candidate folders:"]
    for item in report["wider_drive_search"]["candidate_folders"]:
        lines.append(f"- {item['split']}: {item['folder']} (events={item['event_files']}, annotations={item['annotation_files']}, audited_root={item['inside_dataset_root']})")
    if not report["wider_drive_search"]["candidate_folders"]:
        lines.append("- none discovered")
    lines.append("Search gaps:")
    if report["wider_drive_search"]["search_gaps"]:
        for gap in report["wider_drive_search"]["search_gaps"]:
            lines.append(f"- {gap['path']}: {gap['error']}")
    else:
        lines.append("- none reported")
    return "\n".join(lines) + "\n"


def _ensure_outputs_outside_roots(outputs: Sequence[Path], roots: Sequence[Path]) -> None:
    resolved_roots = [p.expanduser().resolve() for p in roots]
    for output in outputs:
        target = output.expanduser().resolve()
        for root in resolved_roots:
            if target == root or root in target.parents:
                raise ValueError(f"report output must be outside scanned root {root}: {target}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset-root", required=True, help="dataset folder to audit in detail")
    ap.add_argument("--search-root", action="append", help="wider Drive search root; repeat as needed")
    ap.add_argument("--num-classes", type=int, default=2)
    ap.add_argument("--chunk-records", type=int, default=1_000_000)
    ap.add_argument("--json-out", required=True, help="JSON report path outside all scanned roots")
    ap.add_argument("--text-out", required=True, help="human-readable report path outside all scanned roots")
    args = ap.parse_args(argv)
    if args.num_classes <= 0 or args.chunk_records <= 0:
        ap.error("--num-classes and --chunk-records must be positive")
    ds_root = Path(args.dataset_root)
    if args.search_root:
        search_roots = [Path(p) for p in args.search_root]
    else:
        search_roots = [Path(p) for p in ("/content/drive/MyDrive", "/content/drive/Shareddrives") if Path(p).exists()]
    search_roots = list(dict.fromkeys(p.expanduser().resolve() for p in search_roots))
    _ensure_outputs_outside_roots([Path(args.json_out), Path(args.text_out)], [ds_root, *search_roots])
    report = build_report(ds_root, search_roots, args.num_classes, args.chunk_records)
    json_path, text_path = Path(args.json_out), Path(args.text_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8")
    text_path.write_text(human_report(report), encoding="utf-8")
    print(human_report(report))
    print(f"JSON report: {json_path}")
    print(f"Text report: {text_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
