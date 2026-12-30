"""Read-only follow-up for Gen1 event timestamp-order audit failures.

Uses the existing audit JSON to find affected .dat paths, maps event records
read-only, and reports exact inversions plus the current 50 ms searchsorted
window-count discrepancies. It never sorts, removes, or writes dataset data.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "core"))
from event_parser import PropheseeGen1Reader  # noqa: E402


def investigate_recording(record: Dict[str, Any], window_us: int, chunk_records: int) -> Dict[str, Any]:
    ev = record.get("event_file") or {}
    path = Path(ev.get("path", ""))
    out: Dict[str, Any] = {
        "recording_id": record.get("recording_id"), "path": str(path),
        "status": "uninspected", "errors": [], "violations": [],
        "window_us": window_us,
    }
    try:
        reader = PropheseeGen1Reader()
        header = reader.parse_header(str(path))
        t_first, t_last, n_events = reader.get_time_range(str(path), header)
    except OSError as exc:
        out["status"] = "inaccessible"
        out["errors"].append(f"{type(exc).__name__}: {exc}")
        return out
    except Exception as exc:
        out["status"] = "invalid"
        out["errors"].append(f"{type(exc).__name__}: {exc}")
        return out

    payload_bytes = int(header["file_size"] - header["data_start_offset"])
    remainder = payload_bytes % int(header["event_size"])
    out["event_count"] = int(n_events)
    out["event_time_first_last"] = [int(t_first), int(t_last)]
    out["payload_trailing_bytes"] = remainder
    if remainder:
        out["errors"].append(f"payload has {remainder} trailing byte(s)")
    dtype = reader.EVENT_RECORD_DTYPE
    n_windows = max(0, int((int(t_last) - int(t_first)) // window_us))
    actual_counts = np.zeros(n_windows, dtype=np.int64)
    last_t: Optional[int] = None
    last_index: Optional[int] = None
    try:
        mm = np.memmap(
            str(path), dtype=dtype, mode="r", offset=int(header["data_start_offset"]),
            shape=(int(n_events),),
        )
        try:
            for start in range(0, int(n_events), chunk_records):
                stop = min(int(n_events), start + chunk_records)
                ts = mm["t"][start:stop]
                if ts.size == 0:
                    continue
                if last_t is not None and int(ts[0]) < last_t:
                    out["violations"].append({
                        "before_event_index_zero_based": int(last_index),
                        "after_event_index_zero_based": int(start),
                        "timestamp_before": int(last_t), "timestamp_after": int(ts[0]),
                        "delta_after_minus_before": int(ts[0]) - int(last_t),
                    })
                local = np.flatnonzero(ts[1:] < ts[:-1])
                for offset in local.tolist():
                    i = start + int(offset)
                    before, after = int(ts[offset]), int(ts[offset + 1])
                    out["violations"].append({
                        "before_event_index_zero_based": i,
                        "after_event_index_zero_based": i + 1,
                        "timestamp_before": before, "timestamp_after": after,
                        "delta_after_minus_before": after - before,
                    })
                last_t, last_index = int(ts[-1]), stop - 1
                if n_windows:
                    values = ts.astype(np.int64, copy=False)
                    valid = (values >= int(t_first)) & (values < int(t_last))
                    bins = ((values[valid] - int(t_first)) // window_us).astype(np.int64)
                    actual_counts += np.bincount(bins, minlength=n_windows)[:n_windows]

            out["window_count_comparison"] = []
            for wi in range(n_windows):
                t_start = int(t_first) + wi * window_us
                t_end = t_start + window_us
                i0 = int(np.searchsorted(mm["t"], np.uint64(t_start), side="left"))
                i1 = int(np.searchsorted(mm["t"], np.uint64(t_end), side="left"))
                selected = mm["t"][i0:i1]
                selected_inside = int(np.count_nonzero((selected >= t_start) & (selected < t_end)))
                expected = int(actual_counts[wi])
                selected_count = i1 - i0
                if selected_count != expected or selected_inside != selected_count:
                    out["window_count_comparison"].append({
                        "window_index_zero_based": wi, "start_us_inclusive": t_start,
                        "end_us_exclusive": t_end, "linear_scan_events_in_window": expected,
                        "searchsorted_selected_records": selected_count,
                        "searchsorted_selected_records_in_window": selected_inside,
                        "searchsorted_count_delta": selected_count - expected,
                        "selected_records_outside_window": selected_count - selected_inside,
                    })
        finally:
            del mm
    except OSError as exc:
        out["status"] = "inaccessible"
        out["errors"].append(f"{type(exc).__name__}: {exc}")
        return out
    except Exception as exc:
        out["status"] = "invalid"
        out["errors"].append(f"{type(exc).__name__}: {exc}")
        return out

    for violation in out["violations"]:
        for side in ("before", "after"):
            timestamp = violation[f"timestamp_{side}"]
            if int(t_first) <= timestamp < int(t_last):
                window = (timestamp - int(t_first)) // window_us
                violation[f"{side}_window_index_zero_based"] = int(window) if window < n_windows else None
            else:
                violation[f"{side}_window_index_zero_based"] = None
        before_window = violation["before_window_index_zero_based"]
        after_window = violation["after_window_index_zero_based"]
        violation["crosses_50ms_window_boundary"] = (
            before_window is not None and after_window is not None and before_window != after_window
        )
        violation["planned_window_membership"] = (
            "both_inside_same_window" if before_window is not None and before_window == after_window
            else "both_inside_different_windows" if before_window is not None and after_window is not None
            else "one_or_both_outside_planned_windows"
        )
        violation["regression_magnitude_us"] = -violation["delta_after_minus_before"]
    out["status"] = "invalid" if out["violations"] or out["errors"] else "successfully_validated"
    out["violation_count"] = len(out["violations"])
    out["windows_with_searchsorted_count_discrepancy"] = len(out["window_count_comparison"])
    return out


def build_report(audit_path: Path, window_ms: float = 50.0, chunk_records: int = 1_000_000) -> Dict[str, Any]:
    if not np.isfinite(window_ms) or window_ms <= 0:
        raise ValueError("window_ms must be finite and greater than zero")
    if chunk_records <= 0:
        raise ValueError("chunk_records must be greater than zero")
    source = json.loads(audit_path.read_text(encoding="utf-8"))
    records = source["dataset_audit"]["recordings"]
    affected = [r for r in records if int(((r.get("event_file") or {}).get("checks") or {}).get("timestamp_order_violations", 0)) > 0]
    window_us = int(round(window_ms * 1000.0))
    results = [investigate_recording(r, window_us, chunk_records) for r in affected]
    magnitudes = [
        int(v["regression_magnitude_us"])
        for rec in results for v in rec.get("violations", [])
    ]
    return {
        "read_only": True,
        "source_audit": str(audit_path),
        "window_ms": window_ms,
        "chunk_records": chunk_records,
        "recordings_with_reported_order_violations": len(affected),
        "recordings_reinspected": len(results),
        "total_adjacent_violations_recounted": sum(r.get("violation_count", 0) for r in results),
        "regression_magnitude_us": {
            "min": min(magnitudes) if magnitudes else None,
            "median": float(np.median(magnitudes)) if magnitudes else None,
            "max": max(magnitudes) if magnitudes else None,
        },
        "total_searchsorted_windows_with_count_discrepancy": sum(r.get("windows_with_searchsorted_count_discrepancy", 0) for r in results),
        "recordings": results,
    }


def human_report(report: Dict[str, Any]) -> str:
    lines = [
        "Gen1 timestamp-order investigation", "===================================",
        f"Recordings reinspected: {report['recordings_reinspected']}",
        f"Adjacent violations recounted: {report['total_adjacent_violations_recounted']}",
        f"50 ms windows with count discrepancies: {report['total_searchsorted_windows_with_count_discrepancy']}",
        "Event indices below are zero-based.", "",
    ]
    for rec in report["recordings"]:
        lines.append(f"{rec['recording_id']}: {rec['status']} ({rec.get('violation_count', 0)} violation(s))")
        for item in rec.get("violations", []):
            lines.append(
                f"  indices {item['before_event_index_zero_based']} -> {item['after_event_index_zero_based']}: "
                f"t {item['timestamp_before']} -> {item['timestamp_after']} us "
                f"(delta {item['delta_after_minus_before']} us; windows "
                f"{item.get('before_window_index_zero_based')} -> {item.get('after_window_index_zero_based')}; "
                f"crosses={item.get('crosses_50ms_window_boundary')})"
            )
        for item in rec.get("window_count_comparison", []):
            lines.append(
                f"  window {item['window_index_zero_based']}: linear={item['linear_scan_events_in_window']}, "
                f"searchsorted={item['searchsorted_selected_records']}, "
                f"selected_outside={item['selected_records_outside_window']}"
            )
        for error in rec.get("errors", []):
            lines.append(f"  ERROR: {error}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--audit-json", required=True, help="existing audit_gen1_dataset JSON report")
    ap.add_argument("--window-ms", type=float, default=50.0)
    ap.add_argument("--chunk-records", type=int, default=1_000_000)
    ap.add_argument("--json-out", required=True, help="investigation report path outside the dataset")
    ap.add_argument("--text-out", required=True, help="human-readable report path outside the dataset")
    args = ap.parse_args(argv)
    report = build_report(Path(args.audit_json), args.window_ms, args.chunk_records)
    json_path, text_path = Path(args.json_out), Path(args.text_out)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    text_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    text_path.write_text(human_report(report), encoding="utf-8")
    print(human_report(report))
    print(f"JSON report: {json_path}\nText report: {text_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
