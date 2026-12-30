"""Synthetic, read-only tests for the Gen1 dataset audit utility."""
from __future__ import annotations

import importlib.util
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MODULE_PATH = ROOT / "code" / "utils" / "audit_gen1_dataset.py"
SPEC = importlib.util.spec_from_file_location("audit_gen1_dataset", MODULE_PATH)
audit = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(audit)


def write_dat(path: Path, timestamps: list[int]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as stream:
        stream.write(b"% Data file containing TD events.\n% Height 240\n% Width 304\n")
        stream.write(struct.pack("<BB", 0, 8))
        for i, timestamp in enumerate(timestamps):
            x, y, polarity = i % 304, i % 240, i % 2
            packed = x | (y << 14) | (polarity << 28)
            stream.write(struct.pack("<II", timestamp, packed))


def write_ann(path: Path, rows: list[tuple]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    dtype = [("ts", "<u8"), ("x", "<f4"), ("y", "<f4"), ("w", "<f4"),
             ("h", "<f4"), ("class_id", "u1")]
    np.save(path, np.array(rows, dtype=dtype), allow_pickle=False)


class Gen1DatasetAuditTests(unittest.TestCase):
    def test_stream_validation_is_chunked_and_checks_cross_chunk_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            dat = Path(temp) / "clip_td.dat"
            write_dat(dat, [1, 2, 3, 4, 5])
            result = audit._event_file(dat, audit.PropheseeGen1Reader(), chunk_records=2)
            self.assertEqual(result["status"], "successfully_validated")
            self.assertEqual(result["event_count"], 5)
            self.assertEqual(result["chunks_read"], 3)
            self.assertEqual(result["polarity_counts"], {"0": 3, "1": 2})

            write_dat(dat, [1, 2, 3, 2, 5])
            result = audit._event_file(dat, audit.PropheseeGen1Reader(), chunk_records=2)
            self.assertEqual(result["status"], "invalid")
            self.assertEqual(result["checks"]["timestamp_order_violations"], 1)

    def test_annotation_reports_raw_classes_and_partial_boxes_without_clipping(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            ann_path = Path(temp) / "clip_bbox.npy"
            original_rows = [
                (5, 1.0, 1.0, 10.0, 10.0, 0),       # fully inside
                (6, -2.0, 4.0, 10.0, 10.0, 1),      # partially visible
                (7, 400.0, 4.0, 10.0, 10.0, 7),     # wholly outside, invalid class
            ]
            write_ann(ann_path, original_rows)
            before = np.load(ann_path, allow_pickle=False).copy()
            result = audit._annotation_file(ann_path, 2, (304, 240), (0, 10))
            after = np.load(ann_path, allow_pickle=False)
            self.assertEqual(result["status"], "invalid")
            self.assertEqual(result["class_distribution"], {"0": 1, "1": 1, "7": 1})
            self.assertEqual(result["checks"]["out_of_range_class_rows"], 1)
            self.assertEqual(result["box_extent_counts"]["fully_inside"], 1)
            self.assertEqual(result["box_extent_counts"]["partially_visible_outside"], 1)
            self.assertEqual(result["box_extent_counts"]["wholly_outside"], 1)
            self.assertTrue(np.array_equal(before, after))
            self.assertEqual(result["timestamp_alignment"]["annotation_rows_in_raw_event_range"], 3)
            self.assertFalse(result["timestamp_alignment"]["timestamp_shift_applied"])

    def test_one_bad_recording_does_not_mark_other_recordings_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "dataset"
            split = root / "train"
            write_dat(split / "good_td.dat", [1, 2, 3])
            write_ann(split / "good_bbox.npy", [(2, 1, 1, 10, 10, 0)])
            write_dat(split / "bad_td.dat", [1, 3, 2])
            write_ann(split / "bad_bbox.npy", [(2, 1, 1, 10, 10, 0)])
            report = audit.build_report(root, [root], num_classes=2, chunk_records=2)
            statuses = {r["recording_id"]: r["status"] for r in report["dataset_audit"]["recordings"]}
            self.assertEqual(statuses["good"], "successfully_validated")
            self.assertEqual(statuses["bad"], "invalid")
            self.assertEqual(report["wider_drive_search"]["candidate_folders"][0]["event_files"], 2)

    def test_status_classification_keeps_uninspected_distinct(self) -> None:
        self.assertEqual(audit._status([], False, False), "uninspected")
        self.assertEqual(audit._status([], True, True), "inaccessible")
        self.assertEqual(audit._status(["bad"], False, True), "invalid")

    def test_unreadable_recording_is_inaccessible_without_affecting_others(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            missing = root / "missing_bbox.npy"
            result = audit._annotation_file(missing, 2, None, None)
            self.assertEqual(result["status"], "inaccessible")
            self.assertTrue(result["errors"])


if __name__ == "__main__":
    unittest.main()
