"""Extract 5 frames per segment for train/val/test, using benchmark.label.segment_frames
unmodified (imported, not reimplemented). Resumable via frames_manifest.jsonl. A segment that
does not yield exactly --n frames is logged as failed and dropped from its split file (never
replaced by another segment).

    python extract_frames.py --splits train.jsonl val_hdepic.jsonl val_robointer.jsonl test_hdepic.jsonl \
        --hdepic-raw-dir <HD-EPIC raw>/Videos --robointer-primary-dir <robointer videos_primary> \
        --frames-root <dir>/frames --manifest <dir>/frames_manifest.jsonl \
        --n 5 --max-side 640 --quality 85 --workers 8
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.label import segment_frames  # noqa: E402


def _worker_init() -> None:
    """OpenCV's FFmpeg backend decodes H.264 with its own internal multi-threading regardless of
    cv2.setNumThreads() or OPENCV_FFMPEG_CAPTURE_OPTIONS=threads;1 (both tried; neither changed
    measured CPU%% in practice -- a worker still used 600-700% CPU). The only knob that reliably
    caps it is an OS-level CPU affinity pin: each worker process is restricted to exactly one
    physical core, so no matter how many internal threads it spawns, they all time-share that one
    core. This makes --workers N mean exactly N cores, which matters on a shared machine."""
    import os

    try:
        ident = __import__("multiprocessing").current_process()._identity
        worker_index = (ident[0] - 1) if ident else 0
    except Exception:  # noqa: BLE001
        worker_index = 0
    core = worker_index % os.cpu_count()
    os.sched_setaffinity(0, {core})

    import cv2

    cv2.setNumThreads(1)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))


def resolve_video_path(row: dict[str, Any], hdepic_raw_dir: Path, robointer_primary_dir: Path) -> Path:
    if row["source"] == "hdepic":
        video_id = row["episode_id"]
        return hdepic_raw_dir / video_id[:3] / f"{video_id}.mp4"
    chunk = row["src"]["chunk"]
    episode_index = row["src"]["episode_index"]
    return robointer_primary_dir / f"chunk-{chunk:03d}" / f"episode_{episode_index:06d}.mp4"


def extract_one(row: dict[str, Any], video_path: Path, frames_root: Path, n: int, max_side: int,
                 quality: int) -> dict[str, Any]:
    seg_dir = frames_root / row["segment_id"]
    try:
        frames = segment_frames(video_path, row["start_sec"], row["end_sec"], n, max_side, quality)
    except Exception as exc:  # noqa: BLE001
        return {"segment_id": row["segment_id"], "ok": False, "n_frames": 0, "error": str(exc)}
    if len(frames) != n:
        return {"segment_id": row["segment_id"], "ok": False, "n_frames": len(frames), "error": "frame count mismatch"}
    seg_dir.mkdir(parents=True, exist_ok=True)
    sizes = []
    for i, frame in enumerate(frames):
        (seg_dir / f"{i}.jpg").write_bytes(frame)
        sizes.append(len(frame))
    import cv2
    import numpy as np
    img = cv2.imdecode(np.frombuffer(frames[0], dtype="uint8"), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    return {"segment_id": row["segment_id"], "ok": True, "n_frames": n, "width": int(w), "height": int(h),
            "bytes": sum(sizes)}


def filter_kept(rows: list[dict[str, Any]], done: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop any row whose extraction did not succeed (missing from `done`, or ok=False)."""
    return [r for r in rows if done.get(r["segment_id"], {}).get("ok")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=Path, nargs="+", required=True)
    ap.add_argument("--hdepic-raw-dir", type=Path, required=True)
    ap.add_argument("--robointer-primary-dir", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    done: dict[str, dict[str, Any]] = {}
    if args.manifest.exists():
        for r in read_jsonl(args.manifest):
            done[r["segment_id"]] = r

    all_rows: dict[str, list[dict[str, Any]]] = {}
    todo: list[dict[str, Any]] = []
    for split_path in args.splits:
        rows = read_jsonl(split_path)
        all_rows[str(split_path)] = rows
        for r in rows:
            if r["segment_id"] not in done:
                todo.append(r)

    print(f"EXTRACT|total_rows={sum(len(v) for v in all_rows.values())} already_done={len(done)} todo={len(todo)}", flush=True)

    manifest_f = args.manifest.open("a")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init) as ex:
        futures = {
            ex.submit(extract_one, r, resolve_video_path(r, args.hdepic_raw_dir, args.robointer_primary_dir),
                      args.frames_root, args.n, args.max_side, args.quality): r["segment_id"]
            for r in todo
        }
        for i, fut in enumerate(as_completed(futures), 1):
            result = fut.result()
            manifest_f.write(json.dumps(result) + "\n")
            manifest_f.flush()
            done[result["segment_id"]] = result
            if i % 200 == 0 or i == len(todo):
                n_ok = sum(1 for v in done.values() if v["ok"])
                print(f"EXTRACT|{i}/{len(todo)} ok_total={n_ok}", flush=True)
    manifest_f.close()

    n_failed_total = 0
    for split_path_str, rows in all_rows.items():
        kept = filter_kept(rows, done)
        n_failed = len(rows) - len(kept)
        n_failed_total += n_failed
        if n_failed:
            write_jsonl(Path(split_path_str), kept)
        print(f"SPLIT|{split_path_str} kept={len(kept)}/{len(rows)} dropped={n_failed}", flush=True)

    print(f"SUMMARY|n_failed_total={n_failed_total}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
