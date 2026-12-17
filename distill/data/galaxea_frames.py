"""Extract the frames of the chosen Galaxea segments, one archive at a time.

    python distill/data/galaxea_frames.py --splits splits/train.jsonl splits/val_galaxea.jsonl \
        --train-order-max 40000 --repo OpenGalaxea/Galaxea-Open-World-Dataset --revision <pinned> \
        --work /work/galaxea --frames-root /work/data/frames --manifest /work/data/manifests/frames_galaxea.jsonl

For every archive that holds a needed segment: stream the archive from the Hub (never stored
whole), keep only the head-camera video (`observation.images.head_rgb`) of the needed episodes,
extract 5 frames per segment with `extract_frames.extract_one` (longest side 640 px, JPEG 85),
then delete the videos. Several archives stream at once (--streams) while a process pool decodes.
Resumable: segments already in the manifest are skipped, and an archive whose segments are all
done is not downloaded again. Only Galaxea rows are processed; rows of a split whose name starts
with `train` are limited to `order` < --train-order-max.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from extract_frames import extract_one, read_jsonl  # noqa: E402
from galaxea_segments import REPO, open_stream  # noqa: E402

HEAD = "observation.images.head_rgb"


def needed_rows(splits: list[Path], order_max: int | None) -> list[dict[str, Any]]:
    out = []
    for p in splits:
        for r in read_jsonl(p):
            if r["source"] != "galaxea":
                continue
            if p.name.startswith("train") and order_max is not None and int(r["order"]) >= order_max:
                continue
            out.append(r)
    return out


def fetch_videos(repo: str, revision: str | None, archive: str, episodes: set[int], dest: Path) -> dict[int, Path]:
    """Stream one archive and keep the head video of the given episodes."""
    got: dict[int, Path] = {}
    dest.mkdir(parents=True, exist_ok=True)
    with open_stream(repo, f"lerobot/{archive}.tar.gz", revision) as r, tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
        for m in tar:
            if not (m.isfile() and m.name.endswith(".mp4") and f"/{HEAD}/" in m.name):
                continue
            ep = int(Path(m.name).stem.split("_")[-1])
            if ep in episodes:
                path = dest / f"episode_{ep:06d}.mp4"
                with tar.extractfile(m) as src, path.open("wb") as dst:
                    shutil.copyfileobj(src, dst, 8 * 2**20)
                got[ep] = path
                if len(got) == len(episodes):
                    break
    return got


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--splits", type=Path, nargs="+", required=True)
    ap.add_argument("--train-order-max", type=int, default=None)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--streams", type=int, default=4, help="archives downloaded at the same time")
    ap.add_argument("--workers", type=int, default=None, help="decoding processes (default: all cores)")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--quality", type=int, default=85)
    a = ap.parse_args()

    done: set[str] = set()
    if a.manifest.exists():
        done = {r["segment_id"] for r in read_jsonl(a.manifest)}
    rows = [r for r in needed_rows(a.splits, a.train_order_max) if r["segment_id"] not in done]
    by_archive: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_archive[r["src"]["archive"]].append(r)
    print(f"GALAXEA|segments to do: {len(rows)} in {len(by_archive)} archives ({len(done)} already done)", flush=True)

    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    manifest_f = a.manifest.open("a")
    pool = ProcessPoolExecutor(max_workers=a.workers)
    counts = {"ok": 0, "failed": 0, "archives": 0}
    t0 = time.time()

    def write(res: dict[str, Any]) -> None:
        with lock:
            manifest_f.write(json.dumps(res) + "\n")
            manifest_f.flush()
            counts["ok" if res["ok"] else "failed"] += 1

    def one_archive(archive: str) -> None:
        segs = by_archive[archive]
        tmp = a.work / "videos" / archive
        print(f"GALAXEA|start {archive} ({len(segs)} segments)", flush=True)
        try:
            videos = None
            for attempt in range(3):
                try:
                    videos = fetch_videos(a.repo, a.revision, archive, {r["src"]["episode_index"] for r in segs}, tmp)
                    break
                except Exception as exc:  # noqa: BLE001 - network: retry the archive
                    print(f"GALAXEA|{archive}: stream failed ({exc}), retry {attempt + 1}/3", flush=True)
                    time.sleep(30 * (attempt + 1))
            if videos is None:  # nothing written, so a rerun tries this archive again
                print(f"GALAXEA|{archive}: skipped after 3 failed streams", flush=True)
                return
            futs = []
            for r in segs:
                v = videos.get(r["src"]["episode_index"])
                if v is None:
                    write({"segment_id": r["segment_id"], "ok": False, "n_frames": 0, "error": "video not found in archive"})
                    continue
                futs.append(pool.submit(extract_one, r, v, a.frames_root, a.n, a.max_side, a.quality))
            for f in futs:
                write(f.result())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        with lock:
            counts["archives"] += 1
            el = (time.time() - t0) / 60
            print(f"GALAXEA|{counts['archives']}/{len(by_archive)} archives, {counts['ok']} ok, "
                  f"{counts['failed']} failed, {el:.0f} min", flush=True)

    # Archives with the most segments first, so the long downloads overlap with everything else.
    order = sorted(by_archive, key=lambda x: -len(by_archive[x]))
    with ThreadPoolExecutor(a.streams) as ex:
        for f in [ex.submit(one_archive, x) for x in order]:
            f.result()
    pool.shutdown()
    manifest_f.close()
    print(f"GALAXEA|done: {counts['ok']} ok, {counts['failed']} failed", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
