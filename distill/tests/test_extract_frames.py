"""Tests for extract_frames.py's video-path resolution and failed-segment drop logic
(no network, no real video files)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from extract_frames import _worker_init, filter_kept, resolve_video_path  # noqa: E402


def test_worker_init_caps_opencv_threads():
    import cv2

    cv2.setNumThreads(4)  # simulate OpenCV's own default multi-threading
    _worker_init()
    assert cv2.getNumThreads() == 1


def test_worker_init_pins_to_a_single_core():
    import os

    before = os.sched_getaffinity(0)
    try:
        _worker_init()
        assert len(os.sched_getaffinity(0)) == 1
    finally:
        os.sched_setaffinity(0, before)  # restore, so later tests in this process aren't pinned


def test_resolve_video_path_hdepic():
    row = {"source": "hdepic", "episode_id": "P01-20240202-110250"}
    path = resolve_video_path(row, Path("/raw/Videos"), Path("/robo/primary"))
    assert path == Path("/raw/Videos/P01/P01-20240202-110250.mp4")


def test_resolve_video_path_robointer():
    row = {"source": "robointer", "src": {"chunk": 8, "episode_index": 42}}
    path = resolve_video_path(row, Path("/raw/Videos"), Path("/robo/primary"))
    assert path == Path("/robo/primary/chunk-008/episode_000042.mp4")


def test_filter_kept_drops_failed_and_missing():
    rows = [{"segment_id": "a"}, {"segment_id": "b"}, {"segment_id": "c"}]
    done = {"a": {"ok": True}, "b": {"ok": False}}  # c missing entirely
    kept = filter_kept(rows, done)
    assert [r["segment_id"] for r in kept] == ["a"]


def test_filter_kept_keeps_all_when_all_ok():
    rows = [{"segment_id": "a"}, {"segment_id": "b"}]
    done = {"a": {"ok": True}, "b": {"ok": True}}
    assert filter_kept(rows, done) == rows
