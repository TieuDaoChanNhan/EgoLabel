"""Resumable downloader for the DROID subset of InternRobotics/RoboInter-Data.

Two phases, run in order (the second needs to know which episodes build_splits.py selected,
which needs the first phase's parquets already extracted):

    python download_robointer.py data --repo-id InternRobotics/RoboInter-Data \
        --revision <pinned_revision> --chunks 0,8,16,24,... \
        --output <dir> --progress <dir>/progress_data.json
        # -> <dir>/parquet/chunk-NNN/episode_NNNNNN.parquet for every chunk, data tar deleted after

    python download_robointer.py videos --repo-id InternRobotics/RoboInter-Data \
        --revision <pinned_revision> --episodes-file <needed_episodes.jsonl> \
        --output <dir> --progress <dir>/progress_videos.json
        # needed_episodes.jsonl: one {"chunk": int, "episode_index": int} per line
        # -> <dir>/videos_primary/chunk-NNN/episode_NNNNNN.mp4, video tar deleted after

Only data/chunk-{NNN}.tar and videos/chunk-{NNN}.tar are ever downloaded whole (the format does
not support fetching a single episode without its containing chunk); only the needed members are
extracted and kept, and the tar itself is deleted right after to keep disk usage bounded.
"""

from __future__ import annotations

import argparse
import json
import tarfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterable

DATA_PATH_TMPL = "Annotation_with_action_lerobotv21/lerobot_droid_anno/data/chunk-{chunk:03d}.tar"
VIDEO_PATH_TMPL = "Annotation_with_action_lerobotv21/lerobot_droid_anno/videos/chunk-{chunk:03d}.tar"


def load_progress(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {"done_chunks": [], "failed": {}, "counts": {}}


def save_progress(path: Path, state: dict) -> None:
    path.write_text(json.dumps(state, indent=2))


def extract_data_chunk(tar_path: Path, out_dir: Path) -> int:
    """Extract every episode_*.parquet from a data chunk tar into out_dir. Returns count."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    with tarfile.open(tar_path) as tf:
        for member in tf.getmembers():
            name = Path(member.name).name
            if member.isfile() and name.startswith("episode_") and name.endswith(".parquet"):
                with tf.extractfile(member) as src:  # type: ignore[union-attr]
                    (out_dir / name).write_bytes(src.read())
                n += 1
    return n


def extract_video_chunk_primary(tar_path: Path, out_dir: Path, episode_indices: set[int]) -> int:
    """Extract only observation.images.primary/episode_{idx:06d}.mp4 for idx in episode_indices.
    Returns the number of files actually extracted (<= len(episode_indices) if some are missing)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    wanted = {f"episode_{i:06d}.mp4" for i in episode_indices}
    n = 0
    with tarfile.open(tar_path) as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if len(parts) < 2 or parts[-2] != "observation.images.primary":
                continue
            name = parts[-1]
            if name not in wanted:
                continue
            with tf.extractfile(member) as src:  # type: ignore[union-attr]
                (out_dir / name).write_bytes(src.read())
            n += 1
    return n


def run_data_phase(chunks: list[int], out_root: Path, progress_path: Path, state: dict,
                    fetch_tar: Callable[[int], Path], max_retries: int = 3) -> int:
    """fetch_tar(chunk) downloads (or locates, if already cached) data/chunk-NNN.tar and returns
    its local path. Injected so tests can avoid any network call."""
    done = set(state["done_chunks"])
    n_failed_chunks = 0
    for chunk in chunks:
        key = f"data/{chunk}"
        if key in done:
            continue
        attempts = state["failed"].get(key, 0)
        ok = False
        tar_path: Path | None = None
        for attempt in range(attempts, max_retries):
            try:
                tar_path = fetch_tar(chunk)
                ok = True
                break
            except Exception:
                state["failed"][key] = attempt + 1
                save_progress(progress_path, state)
                print(f"RETRY|data chunk={chunk} attempt={attempt + 1}/{max_retries}", flush=True)
                print(traceback.format_exc())
                time.sleep(5)
        if not ok:
            print(f"FAILED|data chunk={chunk} after {max_retries} attempts", flush=True)
            n_failed_chunks += 1
            continue
        out_dir = out_root / "parquet" / f"chunk-{chunk:03d}"
        n = extract_data_chunk(tar_path, out_dir)  # type: ignore[arg-type]
        state["counts"][key] = n
        tar_path.unlink(missing_ok=True)  # type: ignore[union-attr]
        done.add(key)
        state["done_chunks"] = sorted(done)
        state["failed"].pop(key, None)
        save_progress(progress_path, state)
        print(f"DONE|data chunk={chunk} n_parquet={n}", flush=True)
    return n_failed_chunks


def run_video_phase(needed: dict[int, set[int]], out_root: Path, progress_path: Path, state: dict,
                     fetch_tar: Callable[[int], Path], max_retries: int = 3) -> int:
    done = set(state["done_chunks"])
    n_failed_chunks = 0
    for chunk, episode_indices in sorted(needed.items()):
        key = f"videos/{chunk}"
        if key in done:
            continue
        attempts = state["failed"].get(key, 0)
        ok = False
        tar_path: Path | None = None
        for attempt in range(attempts, max_retries):
            try:
                tar_path = fetch_tar(chunk)
                ok = True
                break
            except Exception:
                state["failed"][key] = attempt + 1
                save_progress(progress_path, state)
                print(f"RETRY|videos chunk={chunk} attempt={attempt + 1}/{max_retries}", flush=True)
                print(traceback.format_exc())
                time.sleep(5)
        if not ok:
            print(f"FAILED|videos chunk={chunk} after {max_retries} attempts", flush=True)
            n_failed_chunks += 1
            continue
        out_dir = out_root / "videos_primary" / f"chunk-{chunk:03d}"
        n = extract_video_chunk_primary(tar_path, out_dir, episode_indices)  # type: ignore[arg-type]
        state["counts"][key] = n
        tar_path.unlink(missing_ok=True)  # type: ignore[union-attr]
        if n < len(episode_indices):
            print(f"WARN|videos chunk={chunk} expected={len(episode_indices)} got={n}", flush=True)
        done.add(key)
        state["done_chunks"] = sorted(done)
        state["failed"].pop(key, None)
        save_progress(progress_path, state)
        print(f"DONE|videos chunk={chunk} n_extracted={n}/{len(episode_indices)}", flush=True)
    return n_failed_chunks


def read_needed_episodes(path: Path) -> dict[int, set[int]]:
    needed: dict[int, set[int]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        needed.setdefault(int(row["chunk"]), set()).add(int(row["episode_index"]))
    return needed


def make_hf_fetcher(repo_id: str, revision: str, path_tmpl: str) -> Callable[[int], Path]:
    from huggingface_hub import hf_hub_download

    def fetch(chunk: int) -> Path:
        return Path(hf_hub_download(repo_id, path_tmpl.format(chunk=chunk), repo_type="dataset", revision=revision))

    return fetch


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="phase", required=True)

    p_data = sub.add_parser("data")
    p_data.add_argument("--repo-id", required=True)
    p_data.add_argument("--revision", required=True)
    p_data.add_argument("--chunks", required=True, help="comma-separated chunk indices")
    p_data.add_argument("--output", type=Path, required=True)
    p_data.add_argument("--progress", type=Path, required=True)
    p_data.add_argument("--max-retries", type=int, default=3)

    p_vid = sub.add_parser("videos")
    p_vid.add_argument("--repo-id", required=True)
    p_vid.add_argument("--revision", required=True)
    p_vid.add_argument("--episodes-file", type=Path, required=True)
    p_vid.add_argument("--output", type=Path, required=True)
    p_vid.add_argument("--progress", type=Path, required=True)
    p_vid.add_argument("--max-retries", type=int, default=3)

    args = ap.parse_args()
    state = load_progress(args.progress)

    if args.phase == "data":
        chunks = [int(c) for c in args.chunks.split(",")]
        fetch = make_hf_fetcher(args.repo_id, args.revision, DATA_PATH_TMPL)
        n_failed = run_data_phase(chunks, args.output, args.progress, state, fetch, args.max_retries)
    else:
        needed = read_needed_episodes(args.episodes_file)
        fetch = make_hf_fetcher(args.repo_id, args.revision, VIDEO_PATH_TMPL)
        n_failed = run_video_phase(needed, args.output, args.progress, state, fetch, args.max_retries)

    print(f"SUMMARY|phase={args.phase} failed_chunks={n_failed}", flush=True)
    return 1 if n_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
