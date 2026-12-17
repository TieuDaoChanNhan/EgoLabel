"""Extract HD-EPIC frames one video at a time: download a video, extract the frames of every
needed segment in it, delete the video, move on. Disk use stays at about one video, so the whole
dataset never has to fit on the machine.

    python distill/data/stream_hdepic_frames.py --downloader-repo /data/work/hd-epic-downloader \
        --splits splits/train.jsonl splits/val_hdepic.jsonl splits/test_hdepic.jsonl \
        --train-order-max 12000 --video-dir /data/work/hdepic_tmp \
        --frames-root /data/work/data/frames --manifest /data/work/data/frames_manifest_hdepic.jsonl

Uses the official downloader's md5-checked `download_file` and the same per-segment extraction as
`extract_frames.py` (`extract_one`, 5 frames, longest side 640 px, JPEG quality 85). The server
limits each connection (about 1.3 MB/s), so --downloads videos are fetched at once, and segments
are decoded by a pool of --workers processes. With --shard I --num-shards N only videos I, I+N,
... are processed, so several machines can share the work. Resumable:
segments already in the manifest are skipped, and a video whose segments are all done is never
downloaded again. Only HD-EPIC rows are processed; other sources are ignored. Rows of a split
whose name starts with `train` are limited to `order` < --train-order-max.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.parse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from download_hdepic import load_downloader_module, video_files  # noqa: E402
from extract_frames import extract_one, read_jsonl  # noqa: E402


def needed_rows(splits: list[Path], train_order_max: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in splits:
        for r in read_jsonl(path):
            if r.get("source") != "hdepic":
                continue
            if path.name.startswith("train") and train_order_max is not None and int(r["order"]) >= train_order_max:
                continue
            rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--downloader-repo", type=Path, required=True)
    ap.add_argument("--splits", type=Path, nargs="+", required=True)
    ap.add_argument("--train-order-max", type=int, default=None)
    ap.add_argument("--video-dir", type=Path, required=True, help="temporary folder for one video at a time")
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--downloads", type=int, default=8, help="videos downloaded at the same time")
    ap.add_argument("--workers", type=int, default=None, help="decoding processes (default: all cores)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--done-manifests", type=Path, nargs="*", default=[],
                    help="other manifests (e.g. of other shards) whose segments count as done")
    args = ap.parse_args()

    done: dict[str, dict[str, Any]] = {}
    for m in [args.manifest, *args.done_manifests]:
        if m.exists():
            for r in read_jsonl(m):
                done[r["segment_id"]] = r
    rows = [r for r in needed_rows(args.splits, args.train_order_max) if r["segment_id"] not in done]
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_video[r["episode_id"]].append(r)
    videos = sorted(by_video)[args.shard::args.num_shards]
    print(f"STREAM|segments_todo={sum(len(by_video[v]) for v in videos)} videos_todo={len(videos)} "
          f"already_done={len(done)} shard={args.shard}/{args.num_shards}", flush=True)

    mod = load_downloader_module(args.downloader_repo)
    files = {Path(p).stem: (Path(p), md5) for p, md5 in video_files(mod, args.downloader_repo)}
    args.video_dir.mkdir(parents=True, exist_ok=True)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_f = args.manifest.open("a")
    lock = threading.Lock()
    pool = ProcessPoolExecutor(max_workers=args.workers or os.cpu_count())
    t0 = time.time()
    state = {"videos": 0, "ok": 0, "gb": 0.0}

    def write(res: dict[str, Any]) -> None:
        with lock:
            manifest_f.write(json.dumps(res) + "\n")
            manifest_f.flush()

    def one_video(video_id: str) -> None:
        video_rows = by_video[video_id]
        if video_id not in files:
            for r in video_rows:
                write({"segment_id": r["segment_id"], "ok": False, "n_frames": 0, "error": "video not in downloader list"})
            print(f"STREAM|missing video {video_id}", flush=True)
            return
        rel, md5 = files[video_id]
        local = args.video_dir / rel.name
        url = mod._BASE_URL_ + urllib.parse.quote(str(rel))
        ok = False
        for attempt in range(args.max_retries):
            try:
                mod.download_file(url, local, md5=md5)
                ok = True
                break
            except Exception as exc:  # noqa: BLE001
                print(f"STREAM|retry {video_id} attempt {attempt + 1}: {exc}", flush=True)
                time.sleep(5)
        if not ok:
            print(f"STREAM|failed download {video_id}, will retry on next run", flush=True)
            local.unlink(missing_ok=True)
            return
        size_gb = local.stat().st_size / 1e9
        try:
            futs = [pool.submit(extract_one, r, local, args.frames_root, args.n, args.max_side, args.quality)
                    for r in video_rows]
            n_ok = 0
            for f in futs:
                res = f.result()
                write(res)
                n_ok += bool(res["ok"])
        finally:
            local.unlink(missing_ok=True)
        with lock:
            state["videos"] += 1
            state["ok"] += n_ok
            state["gb"] += size_gb
            el = (time.time() - t0) / 60
            print(f"STREAM|{state['videos']}/{len(videos)} {video_id} {size_gb:.2f} GB segments={len(video_rows)} "
                  f"ok={n_ok} | total ok={state['ok']} {state['gb']:.1f} GB "
                  f"({state['gb'] * 1024 / max(el * 60, 1):.1f} MB/s) elapsed_min={el:.1f}", flush=True)

    with ThreadPoolExecutor(args.downloads) as ex:
        for f in [ex.submit(one_video, v) for v in videos]:
            f.result()
    pool.shutdown()
    manifest_f.close()
    print("STREAM|done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
