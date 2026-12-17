"""Tests for distill/sft/check_token_match.py's pure path logic (no network, no GPU, no model)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))

from check_token_match import read_raw_frames  # noqa: E402


def test_read_raw_frames_returns_bytes_in_order(tmp_path: Path):
    seg_dir = tmp_path / "seg1"
    seg_dir.mkdir()
    for i in range(5):
        (seg_dir / f"{i}.jpg").write_bytes(f"frame{i}".encode())
    frames = read_raw_frames(tmp_path, "seg1", n=5)
    assert frames == [f"frame{i}".encode() for i in range(5)]


def test_read_raw_frames_empty_when_incomplete(tmp_path: Path):
    seg_dir = tmp_path / "seg1"
    seg_dir.mkdir()
    (seg_dir / "0.jpg").write_bytes(b"frame0")
    assert read_raw_frames(tmp_path, "seg1", n=5) == []
