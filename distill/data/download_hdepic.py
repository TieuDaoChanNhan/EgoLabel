"""Resumable downloader for HD-EPIC video files only.

Wraps the official `hd-epic/hd-epic-downloader` script: its own md5-checked, resumable
`download_file` / `choose_files` are reused unmodified (imported directly, not reimplemented).
This adds a `progress.json` (files done/failed, bytes done) and bounded per-file retries across
restarts on top of that.

    python download_hdepic.py --downloader-repo /path/to/hd-epic-downloader \
        --output /path/to/output_dir --progress /path/to/progress.json [--max-retries 3]

`--output` becomes `<output>/HD-EPIC/Videos/P0X/P0X-...mp4` (the official script's own layout).
Run from a node with network access; safe to re-run after any interruption.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import traceback
import urllib.parse
from pathlib import Path
from types import ModuleType


def load_downloader_module(repo_dir: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location("hd_epic_downloader", repo_dir / "hd-epic-downloader.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def video_files(mod: ModuleType, repo_dir: Path) -> list[tuple[Path, str]]:
    """The (relative_path, md5) pairs for actual .mp4 files, filtering out the per-video
    conversion log .json files that live alongside them under the same `Videos/P0X/` folders."""
    import os

    cwd = os.getcwd()
    os.chdir(repo_dir)
    try:
        parts = mod.choose_files(what_filter=["videos"])
    finally:
        os.chdir(cwd)
    files = parts.get("videos", [])
    return sorted(((p, md5) for p, md5 in files if str(p).lower().endswith(".mp4")), key=lambda t: str(t[0]))


def load_progress(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"done": [], "failed": {}, "total_files": 0, "total_bytes_done": 0}


def save_progress(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, indent=2))


def download_all(mod: ModuleType, files: list[tuple[Path, str]], out_root: Path, state: dict,
                  progress_path: Path, max_retries: int, dry_run: bool = False) -> int:
    done = set(state["done"])
    state["total_files"] = len(files)
    for p, md5 in files:
        rel = str(p)
        if rel in done:
            continue
        url = mod._BASE_URL_ + urllib.parse.quote(str(p))
        out_path = out_root / p
        attempts = state["failed"].get(rel, 0)
        ok = False
        for attempt in range(attempts, max_retries):
            try:
                mod.download_file(url, out_path, dry_run=dry_run, md5=md5)
                ok = True
                break
            except Exception:
                state["failed"][rel] = attempt + 1
                save_progress(progress_path, state)
                print(f"RETRY|{rel} attempt={attempt + 1}/{max_retries}", flush=True)
                print(traceback.format_exc(), file=sys.stderr)
                time.sleep(5)
        if ok:
            done.add(rel)
            state["done"] = sorted(done)
            state["failed"].pop(rel, None)
            state["total_bytes_done"] = sum(
                (out_root / Path(f)).stat().st_size for f in done if (out_root / Path(f)).exists()
            )
            save_progress(progress_path, state)
            print(f"DONE|{len(done)}/{len(files)} {rel}", flush=True)
        else:
            print(f"FAILED|{rel} after {max_retries} attempts, giving up (retry on next run)", flush=True)

    n_failed = len(files) - len(done)
    print(f"SUMMARY|done={len(done)} failed={n_failed} total={len(files)}", flush=True)
    return n_failed


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--downloader-repo", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--progress", type=Path, required=True)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="create empty files instead of downloading (testing)")
    args = ap.parse_args()

    mod = load_downloader_module(args.downloader_repo)
    files = video_files(mod, args.downloader_repo)
    state = load_progress(args.progress)
    out_root = (args.output / "HD-EPIC").expanduser().resolve()

    n_failed = download_all(mod, files, out_root, state, args.progress, args.max_retries, dry_run=args.dry_run)
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
