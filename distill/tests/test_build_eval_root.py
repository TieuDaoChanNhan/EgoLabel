"""Tests for distill/sft/build_eval_root.py's pure logic (no network, no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))

from build_eval_root import add_subset, hdepic_video_link_name  # noqa: E402


def test_hdepic_video_link_name_strips_the_videos_hdepic_prefix():
    row = {"video": "videos/hdepic/P09-20240623-120359.mp4"}
    assert hdepic_video_link_name(row) == "P09-20240623-120359.mp4"


def test_add_subset_copies_source_without_mutating_input():
    rows = [{"source": "hdepic", "segment_id": "s1"}, {"source": "robointer", "segment_id": "s2"}]
    out = add_subset(rows)
    assert [r["subset"] for r in out] == ["hdepic", "robointer"]
    assert "subset" not in rows[0]  # original rows untouched
