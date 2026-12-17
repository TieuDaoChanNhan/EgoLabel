"""Tests for hdepic_segments.py's activity-assignment, filtering, and sampling logic, using
small hand-built fake dataframes (no network, no real HD-EPIC data)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from hdepic_segments import (  # noqa: E402
    allocate_with_capacity,
    assign_activity,
    build_raw_segments,
    drop_bad_activity_rows,
    filter_segments,
    largest_remainder_round,
    sample_split_capped,
)


def _activities(rows):
    return pd.DataFrame(rows).reset_index(drop=True)


def test_assign_activity_picks_containing_midpoint():
    acts = _activities([
        {"video_id": "V1", "start_time": 0.0, "end_time": 10.0, "high_level_activity_label": "A"},
        {"video_id": "V1", "start_time": 10.0, "end_time": 20.0, "high_level_activity_label": "B"},
    ])
    by_video = {"V1": acts}
    assert assign_activity("V1", 2.0, 4.0, by_video) == 0  # midpoint 3.0 -> A
    assert assign_activity("V1", 12.0, 14.0, by_video) == 1  # midpoint 13.0 -> B


def test_assign_activity_no_containing_activity_returns_none():
    acts = _activities([{"video_id": "V1", "start_time": 0.0, "end_time": 5.0, "high_level_activity_label": "A"}])
    by_video = {"V1": acts}
    assert assign_activity("V1", 10.0, 12.0, by_video) is None


def test_assign_activity_unknown_video_returns_none():
    assert assign_activity("V404", 1.0, 2.0, {}) is None


def test_assign_activity_tie_breaks_by_overlap_then_earliest_start():
    # Both A and B contain midpoint 5.0 (boundary case: A=[0,10], B=[4,10]).
    # Segment is [3,7] (mid=5). Overlap with A = min(7,10)-max(3,0) = 7. Overlap with B = min(7,10)-max(3,4) = 3.
    acts = _activities([
        {"video_id": "V1", "start_time": 0.0, "end_time": 10.0, "high_level_activity_label": "A"},
        {"video_id": "V1", "start_time": 4.0, "end_time": 10.0, "high_level_activity_label": "B"},
    ])
    by_video = {"V1": acts}
    assert assign_activity("V1", 3.0, 7.0, by_video) == 0  # A has larger overlap

    # Exact tie in overlap -> earliest start wins.
    acts2 = _activities([
        {"video_id": "V1", "start_time": 5.0, "end_time": 15.0, "high_level_activity_label": "LATER"},
        {"video_id": "V1", "start_time": 0.0, "end_time": 10.0, "high_level_activity_label": "EARLIER"},
    ])
    by_video2 = {"V1": acts2}
    # segment [5,10], mid=7.5, both contain it, overlap with LATER=[5,10]->5, overlap with EARLIER=[5,10]->5 (tie)
    idx = assign_activity("V1", 5.0, 10.0, by_video2)
    assert acts2.loc[idx, "high_level_activity_label"] == "EARLIER"


def test_drop_bad_activity_rows_catches_unknown_video_and_reversed_times():
    acts = _activities([
        {"video_id": "V1", "start_time": 0.0, "end_time": 10.0, "high_level_activity_label": "A"},
        {"video_id": "V_TYPO", "start_time": 0.0, "end_time": 10.0, "high_level_activity_label": "B"},
        {"video_id": "V1", "start_time": 20.0, "end_time": 5.0, "high_level_activity_label": "C"},
    ])
    good, bad = drop_bad_activity_rows(acts, {"V1": 100.0})
    assert len(good) == 1
    assert len(bad) == 2


def test_build_raw_segments_sets_task_from_activity():
    narrations = pd.DataFrame([
        {"unique_narration_id": "n1", "participant_id": "P01", "video_id": "V1",
         "start_timestamp": 1.0, "end_timestamp": 2.0, "narration": " open the lid "},
    ])
    acts = _activities([{"video_id": "V1", "start_time": 0.0, "end_time": 10.0, "high_level_activity_label": "Cook"}])
    raw = build_raw_segments(narrations, acts)
    assert raw.loc[0, "task"] == "Cook"
    assert raw.loc[0, "label"] == "open the lid"  # stripped


def test_filter_segments_drops_each_reason():
    df = pd.DataFrame([
        {"video_id": "V1", "start_sec": 0.0, "end_sec": 2.0, "label": "ok", "task": "T"},        # keep
        {"video_id": "V_UNKNOWN", "start_sec": 0.0, "end_sec": 2.0, "label": "ok", "task": "T"},  # video_missing
        {"video_id": "V1", "start_sec": 5.0, "end_sec": 1.0, "label": "ok", "task": "T"},         # start_ge_end
        {"video_id": "V1", "start_sec": 0.0, "end_sec": 99.0, "label": "ok", "task": "T"},        # beyond_video_length
        {"video_id": "V1", "start_sec": 0.0, "end_sec": 0.2, "label": "ok", "task": "T"},         # too_short
        {"video_id": "V1", "start_sec": 0.0, "end_sec": 2.0, "label": "", "task": "T"},           # empty_label
        {"video_id": "V1", "start_sec": 0.0, "end_sec": 2.0, "label": "ok", "task": None},        # no_matching_activity
    ])
    video_durations = {"V1": 50.0}
    filtered, reasons = filter_segments(df, video_durations)
    assert len(filtered) == 1
    assert reasons["video_missing"] == 1
    assert reasons["start_ge_end"] == 1
    assert reasons["beyond_video_length"] == 1
    assert reasons["too_short"] == 1
    assert reasons["empty_label"] == 1
    assert reasons["no_matching_activity"] == 1


def test_largest_remainder_round_sums_exactly_to_total():
    weights = pd.Series({"a": 1.0, "b": 1.0, "c": 1.0})
    result = largest_remainder_round(weights, 10)
    assert sum(result.values()) == 10
    assert set(result) == {"a", "b", "c"}


def test_allocate_with_capacity_respects_caps_and_redistributes():
    weights = pd.Series({"a": 1.0, "b": 1.0})
    capacities = {"a": 2, "b": 100}
    result = allocate_with_capacity(weights, 10, capacities)
    assert result["a"] <= 2
    assert sum(result.values()) == 10


def test_sample_split_capped_hits_target_size_and_short_cap():
    rows = []
    # Participant P1: 100 long segments (2s) and 100 short segments (0.7s).
    for i in range(100):
        rows.append({"participant_id": "P1", "duration": 2.0, "idx": f"long{i}"})
    for i in range(100):
        rows.append({"participant_id": "P1", "duration": 0.7, "idx": f"short{i}"})
    df = pd.DataFrame(rows)
    sampled = sample_split_capped(df, ["P1"], n_total=50, seed=0)
    assert len(sampled) == 50
    n_short = ((sampled["duration"] >= 0.5) & (sampled["duration"] < 1.0)).sum()
    assert n_short <= 50 * 0.15 + 1e-9


def test_sample_split_capped_is_deterministic_given_seed():
    rows = [{"participant_id": "P1", "duration": 2.0, "idx": i} for i in range(50)]
    df = pd.DataFrame(rows)
    a = sample_split_capped(df, ["P1"], n_total=10, seed=0)
    b = sample_split_capped(df, ["P1"], n_total=10, seed=0)
    assert list(a.index) == list(b.index)
