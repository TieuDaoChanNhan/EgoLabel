"""Tests for download_robointer.py's tar-extraction and resume/retry logic, using small
hand-built tar fixtures (no network, does not touch the real RoboInter-Data repo)."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from download_robointer import (  # noqa: E402
    extract_data_chunk,
    extract_video_chunk_primary,
    read_needed_episodes,
    run_data_phase,
    run_video_phase,
)


def _make_tar(path: Path, entries: dict[str, bytes]) -> None:
    with tarfile.open(path, "w") as tf:
        for name, data in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))


def test_extract_data_chunk_only_takes_episode_parquets(tmp_path: Path) -> None:
    tar_path = tmp_path / "chunk-000.tar"
    _make_tar(tar_path, {
        "chunk-000/episode_000000.parquet": b"aaa",
        "chunk-000/episode_000001.parquet": b"bb",
        "chunk-000/README.md": b"not a parquet",
    })
    out_dir = tmp_path / "out"
    n = extract_data_chunk(tar_path, out_dir)
    assert n == 2
    assert (out_dir / "episode_000000.parquet").read_bytes() == b"aaa"
    assert (out_dir / "episode_000001.parquet").read_bytes() == b"bb"
    assert not (out_dir / "README.md").exists()


def test_extract_video_chunk_primary_filters_camera_and_episode(tmp_path: Path) -> None:
    tar_path = tmp_path / "chunk-000.tar"
    _make_tar(tar_path, {
        "chunk-000/observation.images.primary/episode_000119.mp4": b"primary119",
        "chunk-000/observation.images.primary/episode_000400.mp4": b"primary400",
        "chunk-000/observation.images.wrist/episode_000119.mp4": b"wrist119",
    })
    out_dir = tmp_path / "out"
    n = extract_video_chunk_primary(tar_path, out_dir, {119})
    assert n == 1
    assert (out_dir / "episode_000119.mp4").read_bytes() == b"primary119"
    assert not (out_dir / "episode_000400.mp4").exists()


def test_extract_video_chunk_primary_missing_episode_returns_short_count(tmp_path: Path) -> None:
    tar_path = tmp_path / "chunk-000.tar"
    _make_tar(tar_path, {"chunk-000/observation.images.primary/episode_000119.mp4": b"x"})
    out_dir = tmp_path / "out"
    n = extract_video_chunk_primary(tar_path, out_dir, {119, 999})
    assert n == 1


def test_read_needed_episodes_groups_by_chunk(tmp_path: Path) -> None:
    path = tmp_path / "needed.jsonl"
    path.write_text(
        '{"chunk": 0, "episode_index": 119}\n'
        '{"chunk": 0, "episode_index": 400}\n'
        '{"chunk": 8, "episode_index": 7}\n'
    )
    needed = read_needed_episodes(path)
    assert needed == {0: {119, 400}, 8: {7}}


def test_run_data_phase_skips_done_and_extracts_new(tmp_path: Path) -> None:
    tar0 = tmp_path / "src0.tar"
    _make_tar(tar0, {"chunk-000/episode_000000.parquet": b"a"})
    out_root = tmp_path / "out"
    progress = tmp_path / "progress.json"
    state = {"done_chunks": ["data/5"], "failed": {}, "counts": {}}

    calls = []

    def fetch(chunk: int) -> Path:
        calls.append(chunk)
        return tar0

    n_failed = run_data_phase([5, 0], out_root, progress, state, fetch, max_retries=3)

    assert n_failed == 0
    assert calls == [0]  # chunk 5 was already done, only chunk 0 fetched
    assert (out_root / "parquet" / "chunk-000" / "episode_000000.parquet").exists()
    assert not tar0.exists()  # tar deleted after extraction
    assert set(state["done_chunks"]) == {"data/5", "data/0"}


def test_run_data_phase_retries_then_gives_up(tmp_path: Path) -> None:
    out_root = tmp_path / "out"
    progress = tmp_path / "progress.json"
    state = {"done_chunks": [], "failed": {}, "counts": {}}

    def fetch(chunk: int) -> Path:
        raise RuntimeError("network error")

    n_failed = run_data_phase([3], out_root, progress, state, fetch, max_retries=2)

    assert n_failed == 1
    assert state["failed"]["data/3"] == 2
    assert state["done_chunks"] == []


def test_run_video_phase_extracts_only_needed_and_deletes_tar(tmp_path: Path) -> None:
    tar0 = tmp_path / "src.tar"
    _make_tar(tar0, {
        "chunk-000/observation.images.primary/episode_000119.mp4": b"v",
        "chunk-000/observation.images.primary/episode_000400.mp4": b"w",
        "chunk-000/observation.images.wrist/episode_000119.mp4": b"ignored",
    })
    out_root = tmp_path / "out"
    progress = tmp_path / "progress.json"
    state = {"done_chunks": [], "failed": {}, "counts": {}}

    n_failed = run_video_phase({0: {119}}, out_root, progress, state, lambda c: tar0, max_retries=3)

    assert n_failed == 0
    assert (out_root / "videos_primary" / "chunk-000" / "episode_000119.mp4").read_bytes() == b"v"
    assert not (out_root / "videos_primary" / "chunk-000" / "episode_000400.mp4").exists()
    assert not tar0.exists()
    assert state["counts"]["videos/0"] == 1


def test_progress_round_trip_for_robointer(tmp_path: Path) -> None:
    from download_robointer import load_progress, save_progress

    path = tmp_path / "p.json"
    state = {"done_chunks": ["data/0"], "failed": {"data/8": 1}, "counts": {"data/0": 1000}}
    save_progress(path, state)
    assert load_progress(path) == state
