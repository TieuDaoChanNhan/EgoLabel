"""Tests for distill/sft/rows.py (no network, no GPU)."""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))

from rows import dropped_segment_ids, load_label_lookup, rows_for_arm, usable_segment_ids  # noqa: E402

TRAIN_ROWS = [
    {"segment_id": "s2", "order": 2, "task": "t2", "source": "hdepic", "label": "orig2"},
    {"segment_id": "s0", "order": 0, "task": "t0", "source": "hdepic", "label": "orig0"},
    {"segment_id": "s1", "order": 1, "task": "t1", "source": "robointer", "label": "orig1"},
]
GOOD_LOOKUP = {
    "s0": {"segment_id": "s0", "label": "lab0", "json_ok": True, "failed": False},
    "s1": {"segment_id": "s1", "label": "lab1", "json_ok": True, "failed": False},
    "s2": {"segment_id": "s2", "label": "lab2", "json_ok": True, "failed": False},
}


def test_usable_segment_ids_all_present_when_every_rewrite_ok():
    assert usable_segment_ids(TRAIN_ROWS, {"cleaned": GOOD_LOOKUP}) == {"s0", "s1", "s2"}


def test_usable_segment_ids_without_cleaned_labels_keeps_everything():
    assert usable_segment_ids(TRAIN_ROWS, {}) == {"s0", "s1", "s2"}


def test_usable_segment_ids_drops_a_failed_rewrite():
    bad = dict(GOOD_LOOKUP)
    bad["s1"] = {"segment_id": "s1", "label": "", "json_ok": False, "failed": True}
    assert usable_segment_ids(TRAIN_ROWS, {"cleaned": bad}) == {"s0", "s2"}


def test_usable_segment_ids_drops_empty_label_even_if_flagged_ok():
    sneaky = dict(GOOD_LOOKUP)
    sneaky["s0"] = {"segment_id": "s0", "label": "", "json_ok": True, "failed": False}
    assert "s0" not in usable_segment_ids(TRAIN_ROWS, {"cleaned": sneaky})


def test_usable_segment_ids_keeps_a_non_json_but_extracted_label():
    fallback = dict(GOOD_LOOKUP)
    fallback["s1"] = {"segment_id": "s1", "label": "fell back but usable", "json_ok": False, "failed": False}
    assert usable_segment_ids(TRAIN_ROWS, {"cleaned": fallback}) == {"s0", "s1", "s2"}


def test_rows_for_human_use_original_labels_in_order():
    lookups = {"cleaned": GOOD_LOOKUP}
    rows = rows_for_arm(TRAIN_ROWS, usable_segment_ids(TRAIN_ROWS, lookups), "human", lookups)
    assert [r["segment_id"] for r in rows] == ["s0", "s1", "s2"]  # sorted by order, not input order
    assert [r["label"] for r in rows] == ["orig0", "orig1", "orig2"]


def test_rows_for_cleaned_use_the_cleaned_labels():
    lookups = {"cleaned": GOOD_LOOKUP}
    rows = rows_for_arm(TRAIN_ROWS, usable_segment_ids(TRAIN_ROWS, lookups), "cleaned", lookups)
    assert [r["label"] for r in rows] == ["lab0", "lab1", "lab2"]


def test_rows_for_unknown_arm_rejected():
    with pytest.raises(ValueError):
        rows_for_arm(TRAIN_ROWS, {"s0"}, "B", {"cleaned": GOOD_LOOKUP})


def test_dropped_segment_ids_lists_only_the_excluded_ones():
    assert dropped_segment_ids(TRAIN_ROWS, {"s0", "s2"}) == ["s1"]


def test_load_label_lookup_reads_gzipped_jsonl(tmp_path):
    rows = [{"segment_id": "a", "label": "x"}, {"segment_id": "b", "label": "y"}]
    p = tmp_path / "labels.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    lookup = load_label_lookup(p)
    assert lookup["a"]["label"] == "x"
    assert lookup["b"]["label"] == "y"
