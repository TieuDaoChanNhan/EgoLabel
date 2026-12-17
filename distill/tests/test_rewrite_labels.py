"""Tests for distill/teacher/rewrite_labels.py (no network: benchmark.common.chat is monkeypatched)."""

from __future__ import annotations

import sys
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher"))

import rewrite_labels  # noqa: E402
from rewrite_labels import label_one, load_frames  # noqa: E402

ARGS = Namespace(base_url="x", model="m", api_key="k", timeout=1, retries=1, teacher="cand")


def _frames(root: Path, n: int = 5) -> None:
    seg_dir = root / "seg1"
    seg_dir.mkdir()
    for i in range(n):
        (seg_dir / f"{i}.jpg").write_bytes(f"frame{i}".encode())


def test_load_frames_returns_none_when_any_frame_missing(tmp_path: Path):
    _frames(tmp_path, n=4)
    assert load_frames(tmp_path, "seg1", n=5) is None


def test_load_frames_returns_all_bytes_when_complete(tmp_path: Path):
    _frames(tmp_path)
    assert load_frames(tmp_path, "seg1", n=5) == [f"frame{i}".encode() for i in range(5)]


def test_label_one_fails_cleanly_without_cached_frames(tmp_path: Path):
    out = label_one({"segment_id": "seg1", "task": "t", "label": "orig"}, tmp_path, ARGS)
    assert out["failed"] is True
    assert out["json_ok"] is False
    assert out["raw"] == "no cached frames"
    assert out["arm"] == "cleaned"
    assert out["teacher"] == "cand"


def test_label_one_sends_five_images_and_parses_json_reply(tmp_path: Path):
    _frames(tmp_path)
    row = {"segment_id": "seg1", "order": 7, "task": "t", "label": "orig"}
    with patch.object(rewrite_labels, "chat", return_value={"text": '{"label": "pick up the cup"}'}) as mock_chat:
        out = label_one(row, tmp_path, ARGS)
    images = [c for c in mock_chat.call_args[0][2][1]["content"] if c["type"] == "image_url"]
    assert len(images) == 5
    assert out["label"] == "pick up the cup"
    assert out["json_ok"] is True
    assert out["failed"] is False
    assert out["order"] == 7


def test_label_one_keeps_non_json_reply(tmp_path: Path):
    _frames(tmp_path)
    with patch.object(rewrite_labels, "chat", return_value={"text": "pick up the cup"}):
        out = label_one({"segment_id": "seg1", "task": "t", "label": "orig"}, tmp_path, ARGS)
    assert out["label"] == "pick up the cup"
    assert out["json_ok"] is False
    assert out["failed"] is False  # a non-empty label is not treated as a failure
