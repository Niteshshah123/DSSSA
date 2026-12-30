"""Read-only inventory and compatibility audit for Prophesee Gen1 datasets.

The utility prints JSON to stdout and never writes inside the supplied dataset
root. Event files are inspected through their headers and first/last records;
annotation arrays are loaded read-only with pickle disabled.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "code" / "core"))

from event_parser import EventParser


SPLIT_ALIASES = {
    "train": "train",
    "training": "train",
    "val": "validation",
    "valid": "validation",
    "validation": "validation",
    "dev": "validation",
    "test": "test",
    "testing": "test",
}
REQUIRED_ANN_FIELDS = {"x", "y", "w", "h", "class_id"}


def split_name(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    for component in reversed(rel.parts[:-1]):
        key = component.casefold()
        if key in SPLIT_ALIASES:
            return SPLIT_ALIASES[key]
    return "unassigned"


def recording_id(path: Path, suffix: str) -> str:
    name = path.name
    return name[:-len(suffix)] if name.endswith(suffix) else path.stem


def dtype_description(dtype: np.dtype) -> Any:
    if dtype.names:
        return [{"name": name, "dtype": str(dtype.fields[name][0])} for name in dtype.names]
    return str(dtype)


def inspect_annotation(path: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"path": str(path), "readable": False}
    try:
        arr = np.load(str(path), mmap_mode="r", allow_pickle=False)
        info.update({
            "readable": True,
            "shape": list(arr.shape),
            "ndim": int(arr.ndim),
            "row_count": int(arr.shape[0]) if arr.ndim else 1,
            "dtype": dtype_description(arr.dtype),
            "structured": arr.dtype.names is not None,
        })
        if arr.dtype.names:
            fields = set(arr.dtype.names)
            info["fields"] = list(arr.dtype.names)
            info["missing_required_fields"] = sorted(REQUIRED_ANN_FIELDS - fields)
            ranges: Dict[str, Any] = {}
            for name in arr.dtype.names:
                field = arr[name]
                if field.size and field.dtype.kind in "iuf":
                    ranges[name] = {
                        "min": field.min().item(),
                        "max": field.max().item(),
                        "dtype": str(field.dtype),
                    }
            info["numeric_field_ranges"] = ranges
        del arr
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def inspect_event(path: Path, parser: EventParser) -> Dict[str, Any]:
    info: Dict[str, Any] = {"path": str(path), "readable": False}
    try:
        header = parser.reader.parse_header(str(path))
        t_min, t_max, event_count = parser.reader.get_time_range(str(path), header)
        data_bytes = int(header["file_size"] - header["data_start_offset"])
        remainder = data_bytes % int(header["event_size"])
        info.update({
            "readable": True,
            "event_type": int(header["event_type"]),
            "event_size_bytes": int(header["event_size"]),
            "sensor_width": int(header["width"]),
            "sensor_height": int(header["height"]),
            "file_size_bytes": int(header["file_size"]),
            "event_count": int(event_count),
            "first_timestamp": int(t_min),
            "last_timestamp": int(t_max),
            "event_data_trailing_bytes": int(remainder),
            "format_compatible": remainder == 0 and int(header["event_size"]) == 8,
        })
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def iter_files(root: Path, scan_errors: List[str]) -> Iterable[Path]:
    def onerror(exc: OSError) -> None:
        scan_errors.append(f"{type(exc).__name__}: {exc}")

    for current, dirs, files in os.walk(root, followlinks=False, onerror=onerror):
        dirs.sort()
        for filename in sorted(files):
            yield Path(current) / filename


def json_metadata(paths: Iterable[Path], size_limit: int = 1_000_000) -> List[Dict[str, Any]]:
    results = []
    for path in paths:
        item: Dict[str, Any] = {"path": str(path)}
        try:
            item["size_bytes"] = path.stat().st_size
        except OSError as exc:
            item["status"] = "unreadable_metadata"
            item["error"] = f"{type(exc).__name__}: {exc}"
            results.append(item)
            continue
        if item["size_bytes"] > size_limit:
            item["status"] = "not_read_large_file"
        else:
            try:
                obj = json.loads(path.read_text(encoding="utf-8"))
                item["status"] = "readable_json"
                item["top_level_type"] = type(obj).__name__
                item["top_level_keys"] = list(obj.keys()) if isinstance(obj, dict) else None
            except Exception as exc:
                item["status"] = "unreadable_json"
                item["error"] = f"{type(exc).__name__}: {exc}"
        results.append(item)
    return results


def audit(root: Path) -> Dict[str, Any]:
    root = root.expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"dataset root is not a directory: {root}")

    scan_errors: List[str] = []
    all_files = list(iter_files(root, scan_errors))
    extension_counts = Counter(path.suffix.casefold() or "[no extension]" for path in all_files)
    event_files = sorted(path for path in all_files if path.name.endswith("_td.dat"))
    annotation_files = sorted(path for path in all_files if path.name.endswith("_bbox.npy"))
    other_dat = sorted(path for path in all_files if path.suffix.casefold() == ".dat" and not path.name.endswith("_td.dat"))
    other_npy = sorted(path for path in all_files if path.suffix.casefold() == ".npy" and not path.name.endswith("_bbox.npy"))
    metadata_files = sorted(path for path in all_files if path.suffix.casefold() == ".json")

    parser = EventParser(validate_on_load=False)
    event_info = {path: inspect_event(path, parser) for path in event_files}
    annotation_info = {path: inspect_annotation(path) for path in annotation_files}

    annotation_by_path = {path: path for path in annotation_files}
    event_to_annotation: Dict[Path, Optional[Path]] = {}
    annotation_to_event: Dict[Path, Optional[Path]] = {path: None for path in annotation_files}
    for event in event_files:
        expected = event.with_name(recording_id(event, "_td.dat") + "_bbox.npy")
        paired = annotation_by_path.get(expected)
        event_to_annotation[event] = paired
        if paired is not None:
            annotation_to_event[paired] = event

    split_counts: Dict[str, Dict[str, Any]] = {
        name: {"event_files": 0, "annotation_files": 0, "paired_event_files": 0,
              "missing_annotations": 0, "unpaired_annotations": 0}
        for name in ("train", "validation", "test", "unassigned")
    }
    event_ids: Dict[str, set[str]] = defaultdict(set)
    annotation_ids: Dict[str, set[str]] = defaultdict(set)
    event_name_paths: Dict[str, List[Path]] = defaultdict(list)
    folder_counts: Dict[str, Counter] = defaultdict(Counter)

    for path in all_files:
        rel_parent = str(path.parent.relative_to(root)) or "."
        folder_counts[rel_parent][path.suffix.casefold() or "[no extension]"] += 1
    for path in event_files:
        split = split_name(path, root)
        split_counts[split]["event_files"] += 1
        event_ids[split].add(recording_id(path, "_td.dat"))
        event_name_paths[path.name].append(path)
        if event_to_annotation[path] is None:
            split_counts[split]["missing_annotations"] += 1
        else:
            split_counts[split]["paired_event_files"] += 1
    for path in annotation_files:
        split = split_name(path, root)
        split_counts[split]["annotation_files"] += 1
        annotation_ids[split].add(recording_id(path, "_bbox.npy"))
        if annotation_to_event[path] is None:
            split_counts[split]["unpaired_annotations"] += 1

    duplicate_event_names = {
        name: [str(path) for path in paths]
        for name, paths in event_name_paths.items() if len(paths) > 1
    }
    split_pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    overlap = {
        f"{left}_vs_{right}": sorted(event_ids[left] & event_ids[right])
        for left, right in split_pairs
    }

    schema_groups: Dict[str, Dict[str, Any]] = {}
    annotation_total_rows = 0
    annotation_row_minmax: Dict[str, Dict[str, Any]] = {}
    annotation_classes: set[Any] = set()
    for path, info in annotation_info.items():
        if not info.get("readable"):
            continue
        annotation_total_rows += int(info.get("row_count", 0))
        signature = json.dumps({"shape_ndim": info.get("ndim"), "dtype": info.get("dtype")}, sort_keys=True)
        group = schema_groups.setdefault(signature, {
            "ndim": info.get("ndim"), "dtype": info.get("dtype"), "file_count": 0,
            "row_count_min": None, "row_count_max": None, "examples": [],
        })
        rows = int(info.get("row_count", 0))
        group["file_count"] += 1
        group["row_count_min"] = rows if group["row_count_min"] is None else min(group["row_count_min"], rows)
        group["row_count_max"] = rows if group["row_count_max"] is None else max(group["row_count_max"], rows)
        if len(group["examples"]) < 3:
            group["examples"].append(str(path))

        for field, values in info.get("numeric_field_ranges", {}).items():
            current = annotation_row_minmax.setdefault(field, {"min": values["min"], "max": values["max"], "dtype_variants": set()})
            current["min"] = min(current["min"], values["min"])
            current["max"] = max(current["max"], values["max"])
            current["dtype_variants"].add(values["dtype"])
        if "class_id" in info.get("numeric_field_ranges", {}):
            arr = np.load(str(path), mmap_mode="r", allow_pickle=False)
            if arr.size:
                annotation_classes.update(np.unique(arr["class_id"]).tolist())
            del arr

    # Check box extents against the paired event sensor dimensions.
    bounds_summary = {"paired_annotations_checked": 0, "invalid_box_count": 0, "files_with_invalid_boxes": []}
    for event, annotation in event_to_annotation.items():
        if annotation is None or not event_info[event].get("readable"):
            continue
        ann = annotation_info[annotation]
        if not ann.get("readable") or ann.get("missing_required_fields"):
            continue
        arr = np.load(str(annotation), mmap_mode="r", allow_pickle=False)
        if not arr.dtype.names or not REQUIRED_ANN_FIELDS.issubset(arr.dtype.names):
            del arr
            continue
        width = int(event_info[event]["sensor_width"])
        height = int(event_info[event]["sensor_height"])
        x, y = arr["x"], arr["y"]
        w, h = arr["w"], arr["h"]
        invalid = (x < 0) | (y < 0) | (w <= 0) | (h <= 0) | (x + w > width) | (y + h > height)
        count = int(np.count_nonzero(invalid))
        bounds_summary["paired_annotations_checked"] += 1
        bounds_summary["invalid_box_count"] += count
        if count:
            bounds_summary["files_with_invalid_boxes"].append({"path": str(annotation), "invalid_boxes": count})
        del arr

    for group in schema_groups.values():
        group["row_count_range"] = [group.pop("row_count_min"), group.pop("row_count_max")]
    for value in annotation_row_minmax.values():
        value["dtype_variants"] = sorted(value["dtype_variants"])

    sensors = Counter(
        (int(info["sensor_width"]), int(info["sensor_height"]))
        for info in event_info.values() if info.get("readable")
    )
    event_compat_failures = [
        {"path": str(path), "error": info.get("error", "invalid event record alignment")}
        for path, info in event_info.items() if not info.get("format_compatible", False)
    ]
    annotation_compat_failures = [
        {"path": str(path), "error": info.get("error", "missing required fields: " + ", ".join(info.get("missing_required_fields", [])))}
        for path, info in annotation_info.items()
        if not info.get("readable") or info.get("missing_required_fields")
    ]

    folders = [
        {"relative_path": folder, "files_by_extension": dict(sorted(counts.items())),
         "event_files": counts.get(".dat", 0), "annotation_files": counts.get(".npy", 0)}
        for folder, counts in sorted(folder_counts.items())
        if counts.get(".dat", 0) or counts.get(".npy", 0)
    ]
    known_split_event_counts = {key: split_counts[key]["event_files"] for key in ("train", "validation", "test")}
    overlap_clean = all(not values for values in overlap.values())

    return {
        "root": str(root),
        "read_only": True,
        "directory_walk_complete": not scan_errors,
        "scan_errors": scan_errors,
        "summary": {
            "total_files": len(all_files),
            "extension_counts": dict(sorted(extension_counts.items())),
            "gen1_event_files": len(event_files),
            "gen1_annotation_files": len(annotation_files),
            "paired_event_files": sum(1 for value in event_to_annotation.values() if value is not None),
            "event_files_missing_annotations": sum(1 for value in event_to_annotation.values() if value is None),
            "annotations_without_event_files": sum(1 for value in annotation_to_event.values() if value is None),
            "annotation_rows_total": annotation_total_rows,
            "unique_sensor_resolutions_width_height": [
                {"width": width, "height": height, "event_file_count": count}
                for (width, height), count in sorted(sensors.items())
            ],
        },
        "split_counts": split_counts,
        "split_availability": {
            "train": known_split_event_counts["train"] > 0,
            "validation": known_split_event_counts["validation"] > 0,
            "test": known_split_event_counts["test"] > 0,
            "all_three_present": all(known_split_event_counts[name] > 0 for name in ("train", "validation", "test")),
        },
        "split_overlap_by_recording_id": overlap,
        "split_overlap_clean": overlap_clean,
        "duplicate_event_filenames": duplicate_event_names,
        "dataset_folders": folders,
        "annotation_schema_variants": list(schema_groups.values()),
        "annotation_numeric_field_global_ranges": annotation_row_minmax,
        "annotation_class_ids": sorted(annotation_classes),
        "annotation_box_bounds": bounds_summary,
        "event_format_failures": event_compat_failures,
        "annotation_compatibility_failures": annotation_compat_failures,
        "other_dat_files_not_named_td": [str(path) for path in other_dat],
        "other_npy_files_not_named_bbox": [str(path) for path in other_npy],
        "json_metadata": json_metadata(metadata_files),
        "hash_based_duplicate_detection": "not performed; duplicate detection uses recording basenames and split IDs",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="/content/drive/MyDrive/DataSet",
        help="read-only dataset directory to recursively inspect",
    )
    args = parser.parse_args()
    report = audit(Path(args.root))
    print(json.dumps(report, indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
