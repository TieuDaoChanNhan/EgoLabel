"""Tests for the resume/retry/progress logic in download_hdepic.py, using a fake downloader
module (no network, does not touch the real hd-epic-downloader internals)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from download_hdepic import download_all, load_progress, save_progress, video_files  # noqa: E402


def make_fake_module(fail_once: set[str] | None = None, always_fail: set[str] | None = None) -> ModuleType:
    fail_once = fail_once or set()
    always_fail = always_fail or set()
    calls: list[str] = []

    def download_file(url, output_path, dry_run=False, md5=None):
        rel = str(output_path)
        calls.append(rel)
        if any(rel.endswith(name) for name in always_fail):
            raise RuntimeError("simulated permanent failure")
        if any(rel.endswith(name) for name in fail_once) and calls.count(rel) == 1:
            raise RuntimeError("simulated transient failure")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"x" * 10)

    mod = SimpleNamespace(download_file=download_file, _BASE_URL_="https://example.invalid/", _calls=calls)
    return mod  # type: ignore[return-value]


def test_video_files_filters_to_mp4_and_sorts(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "data").mkdir(parents=True)
    (repo / "data" / "md5.txt").write_text(
        "aaa  ./readme.txt\n"
        "bbb  ./Videos/P08/P08-20240614-085000.mp4\n"
        "ccc  ./Videos/P08/P08-20240614-085000_vrs_to_mp4_log.json\n"
        "ddd  ./Videos/P01/P01-20240202-110250.mp4\n"
        "eee  ./VRS/P08/P08-20240614-085000.vrs\n"
    )
    import importlib.util

    downloader_src = (
        "import re\nfrom pathlib import Path\n\n"
        "def choose_files(what_filter=None, participants_filter=None, video_ids_filter=None):\n"
        "    parts = {}\n"
        "    participant_pattern = re.compile(r'P0[0-9]')\n"
        "    with open(Path('data/md5.txt').resolve(), 'r') as f:\n"
        "        for line in f:\n"
        "            splits = line.split()\n"
        "            md5 = splits[0]\n"
        "            p = Path(' '.join(splits[1:]).strip())\n"
        "            if len(p.suffixes) == 0:\n"
        "                continue\n"
        "            what = p\n"
        "            while str(what.parent) != '.':\n"
        "                what = what.parent\n"
        "            if what == p:\n"
        "                what = 'root'\n"
        "            else:\n"
        "                what = what.name.lower()\n"
        "            if what_filter is not None and what not in what_filter:\n"
        "                continue\n"
        "            parts.setdefault(what, []).append((p, md5))\n"
        "    return parts\n"
    )
    (repo / "hd-epic-downloader.py").write_text(downloader_src)

    from download_hdepic import load_downloader_module

    mod = load_downloader_module(repo)
    files = video_files(mod, repo)
    rels = [str(p) for p, _ in files]
    assert rels == ["Videos/P01/P01-20240202-110250.mp4", "Videos/P08/P08-20240614-085000.mp4"]


def test_download_all_skips_already_done(tmp_path: Path) -> None:
    mod = make_fake_module()
    files = [(Path("Videos/P01/a.mp4"), "md5a"), (Path("Videos/P01/b.mp4"), "md5b")]
    out_root = tmp_path / "out"
    progress = tmp_path / "progress.json"
    state = {"done": [str(files[0][0])], "failed": {}, "total_files": 0, "total_bytes_done": 0}

    n_failed = download_all(mod, files, out_root, state, progress, max_retries=3)

    assert n_failed == 0
    assert mod._calls == [str(out_root / files[1][0])]  # only the not-yet-done file was touched
    assert set(state["done"]) == {str(files[0][0]), str(files[1][0])}


def test_download_all_retries_transient_failure_then_succeeds(tmp_path: Path) -> None:
    mod = make_fake_module(fail_once={"a.mp4"})
    files = [(Path("Videos/P01/a.mp4"), "md5a")]
    out_root = tmp_path / "out"
    progress = tmp_path / "progress.json"
    state = {"done": [], "failed": {}, "total_files": 0, "total_bytes_done": 0}

    n_failed = download_all(mod, files, out_root, state, progress, max_retries=3)

    assert n_failed == 0
    assert state["done"] == [str(files[0][0])]
    assert "Videos/P01/a.mp4" not in state["failed"]


def test_download_all_gives_up_after_max_retries(tmp_path: Path) -> None:
    mod = make_fake_module(always_fail={"a.mp4"})
    files = [(Path("Videos/P01/a.mp4"), "md5a")]
    out_root = tmp_path / "out"
    progress = tmp_path / "progress.json"
    state = {"done": [], "failed": {}, "total_files": 0, "total_bytes_done": 0}

    n_failed = download_all(mod, files, out_root, state, progress, max_retries=2)

    assert n_failed == 1
    assert state["done"] == []
    assert state["failed"]["Videos/P01/a.mp4"] == 2


def test_download_all_resumes_retry_budget_across_calls(tmp_path: Path) -> None:
    """A file that failed once in a previous run should only get (max_retries - 1) more
    attempts in the next run, not a fresh budget."""
    mod = make_fake_module(always_fail={"a.mp4"})
    files = [(Path("Videos/P01/a.mp4"), "md5a")]
    out_root = tmp_path / "out"
    progress = tmp_path / "progress.json"
    state = {"done": [], "failed": {"Videos/P01/a.mp4": 2}, "total_files": 0, "total_bytes_done": 0}

    download_all(mod, files, out_root, state, progress, max_retries=3)

    assert len(mod._calls) == 1  # only 1 more attempt allowed (3 - 2 already spent)


def test_progress_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "progress.json"
    state = {"done": ["a", "b"], "failed": {"c": 1}, "total_files": 3, "total_bytes_done": 20}
    save_progress(path, state)
    loaded = load_progress(path)
    assert loaded == state


def test_load_progress_missing_file_returns_empty_state(tmp_path: Path) -> None:
    state = load_progress(tmp_path / "does_not_exist.json")
    assert state == {"done": [], "failed": {}, "total_files": 0, "total_bytes_done": 0}
