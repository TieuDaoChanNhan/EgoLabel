"""Tests for robointer_segments.py's time_clip parsing, camera choice, filtering, and the
frame<->second conversion used for the output schema (no network, no real RoboInter data)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repo root, for benchmark.label

from benchmark.label import sample_indices  # noqa: E402
from robointer_segments import (  # noqa: E402
    choose_camera_per_root,
    filter_candidates,
    index_roots,
    parse_time_clip,
    to_schema_rows,
)


def test_parse_time_clip_valid():
    assert parse_time_clip("[[0, 168], [169, 267]]") == [(0, 168), (169, 267)]


def test_parse_time_clip_invalid_returns_none():
    assert parse_time_clip("not json") is None
    assert parse_time_clip(None) is None


def test_frame_to_second_conversion_round_trips_through_sample_indices():
    """start_sec = start_f/fps, end_sec = end_f/fps must recover exactly (start_f, end_f) when
    fed back through benchmark.label.sample_indices's own start_sec*fps / end_sec*fps rounding,
    per the step-0 spec."""
    fps = 10.0
    nframes = 500
    for start_f, end_f in [(0, 168), (169, 267), (3, 3), (0, 499), (412, 480)]:
        start_sec = start_f / fps
        end_sec = end_f / fps
        recovered_start = int(round(start_sec * fps))
        recovered_end = int(round(end_sec * fps))
        assert recovered_start == start_f
        assert recovered_end == end_f
        # and sample_indices itself returns indices within [start_f, end_f], anchored at both ends
        idx = sample_indices(nframes, recovered_start, recovered_end, 5)
        assert idx[0] == start_f
        assert idx[-1] == end_f


def test_choose_camera_per_root_is_deterministic_and_covers_all_roots():
    roots = {
        "100": {"exterior_image_1_left": (0, 1), "exterior_image_2_left": (0, 2)},
        "200": {"exterior_image_1_left": (0, 3), "exterior_image_2_left": (0, 4)},
    }
    a = choose_camera_per_root(roots, seed=0)
    b = choose_camera_per_root(roots, seed=0)
    assert a == b
    assert set(a) == {"100", "200"}
    assert all(v in ("exterior_image_1_left", "exterior_image_2_left") for v in a.values())


def test_choose_camera_per_root_handles_single_view_root():
    roots = {"100": {"exterior_image_1_left": (0, 1)}}
    chosen = choose_camera_per_root(roots, seed=0)
    assert chosen["100"] == "exterior_image_1_left"


def _candidates_df(rows):
    return pd.DataFrame(rows)


def test_filter_candidates_excludes_roots():
    df = _candidates_df([
        {"root": "BAD", "camera_view": "v", "instruction": "do x", "substask": "pick up the cup",
         "quality": "Primary", "start_frame": 0, "end_frame": 10},
        {"root": "GOOD", "camera_view": "v", "instruction": "do x", "substask": "pick up the cup",
         "quality": "Primary", "start_frame": 0, "end_frame": 10},
    ])
    filtered, reasons = filter_candidates(df, exclude_roots={"BAD"}, fps=10.0)
    assert list(filtered["root"]) == ["GOOD"]
    assert reasons["excluded_root"] == 1


def test_filter_candidates_drops_junk_instruction_and_substask():
    df = _candidates_df([
        {"root": "A", "camera_view": "v", "instruction": "invalid", "substask": "pick up the cup",
         "quality": "Primary", "start_frame": 0, "end_frame": 10},
        {"root": "B", "camera_view": "v", "instruction": "do x", "substask": "no action",
         "quality": "Primary", "start_frame": 0, "end_frame": 10},
        {"root": "C", "camera_view": "v", "instruction": "do x", "substask": "pick up the cup",
         "quality": "Primary", "start_frame": 0, "end_frame": 10},
    ])
    filtered, reasons = filter_candidates(df, exclude_roots=set(), fps=10.0)
    assert list(filtered["root"]) == ["C"]
    assert reasons["junk_instruction"] == 1
    assert reasons["junk_substask"] == 1


def test_filter_candidates_drops_too_short():
    df = _candidates_df([
        {"root": "A", "camera_view": "v", "instruction": "do x", "substask": "pick up the cup",
         "quality": "Primary", "start_frame": 0, "end_frame": 2},  # 0.2s at fps=10, too short
        {"root": "B", "camera_view": "v", "instruction": "do x", "substask": "pick up the cup",
         "quality": "Primary", "start_frame": 0, "end_frame": 10},  # 1.0s, ok
    ])
    filtered, reasons = filter_candidates(df, exclude_roots=set(), fps=10.0)
    assert list(filtered["root"]) == ["B"]
    assert reasons["too_short"] == 1


def test_filter_candidates_drops_root_with_any_unrated_substask():
    df = _candidates_df([
        {"root": "A", "camera_view": "v", "instruction": "do x", "substask": "pick up the cup",
         "quality": "Primary", "start_frame": 0, "end_frame": 10},
        {"root": "A", "camera_view": "v", "instruction": "do x", "substask": "place the cup",
         "quality": "", "start_frame": 10, "end_frame": 20},  # unrated -> whole root A dropped
        {"root": "B", "camera_view": "v", "instruction": "do x", "substask": "pick up the cup",
         "quality": "Secondary", "start_frame": 0, "end_frame": 10},
    ])
    filtered, reasons = filter_candidates(df, exclude_roots=set(), fps=10.0)
    assert list(filtered["root"]) == ["B"]
    assert reasons["quality_not_all_rated"] == 2  # both of root A's rows dropped


def test_to_schema_rows_fields():
    df = _candidates_df([
        {"root": "10040", "camera_view": "exterior_image_1_left", "chunk": 0, "episode_index": 119,
         "seg_index": 0, "instruction": "pick up the canned drink", "substask": "pick up the can",
         "start_frame": 0, "end_frame": 168, "duration": 16.8},
    ])
    rows = to_schema_rows(df, fps=10.0)
    r = rows[0]
    assert r["segment_id"] == "robointer/10040_exterior_image_1_left/00"
    assert r["source"] == "robointer"
    assert r["group_id"] == "10040"
    assert r["start_sec"] == 0.0
    assert r["end_sec"] == 16.8
    assert r["video"] == "videos/robointer/chunk-000/episode_000119.mp4"
    assert r["task"] == "pick up the canned drink"
    assert r["label"] == "pick up the can"


def test_index_roots_splits_root_from_camera_view(tmp_path: Path) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    chunk_dir = tmp_path / "chunk-000"
    chunk_dir.mkdir()
    table = pa.table({
        "episode_name": ["10040_exterior_image_1_left"] * 3,
        "camera_view": ["exterior_image_1_left"] * 3,
        "episode_index": [119, 119, 119],
    })
    pq.write_table(table, chunk_dir / "episode_000119.parquet")
    roots = index_roots([chunk_dir])
    assert roots == {"10040": {"exterior_image_1_left": (0, 119)}}
