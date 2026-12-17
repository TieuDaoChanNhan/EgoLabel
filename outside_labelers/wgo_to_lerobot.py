"""Turn the WGO-Bench episodes into LeRobot v3.0 datasets that lerobot-annotate can read.

Our own exporter (language_module/lerobot_export.py) writes 8x8 black placeholder images and no
video, because the real dataset is written elsewhere. lerobot-annotate watches the camera video,
so this writes real video:

  - one dataset per (subset, resolution): a LeRobot feature has one fixed shape, and HomER mixes
    portrait and landscape episodes. Frames keep their original pixels (no resize, no padding).
  - fixed --fps (default 10): HomER is variable-rate (20-30 fps). Frame i shows the source frame
    on screen at t = i / fps (last frame with pts <= t), so dataset time = source time (+-1/fps).
  - action / observation.state: one dummy float (the tool only reads the camera and the task).
  - task: the WGO episode instruction, the same text every benchmark labeler gets.
  - episode_map.json in each dataset: episode_index -> WGO episode_id, for lerobot_readback.py.

Video uses LeRobot's default encoder (AV1, yuv420p) and is decoded with PyAV, so torchcodec is not
needed.

    python wgo_to_lerobot.py --root $WGO --out $LR [--episodes 2] [--subset homer]
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

CAM = "observation.images.cam"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def probe(path: Path) -> dict:
    import av

    with av.open(str(path)) as c:
        s = c.streams.video[0]
        w, h = s.codec_context.width, s.codec_context.height
        last, first = None, None
        n = 0
        for f in c.decode(s):
            t = float(f.pts * s.time_base)
            first = t if first is None else first
            last = t
            n += 1
        rate = float(s.average_rate or 0)
    dur = (last - first) + (1.0 / rate if rate else 0.0)
    return {"width": w, "height": h, "frames": n, "source_fps": round(rate, 3), "duration_s": round(dur, 4), "first_pts": first}


def resampled_frames(path: Path, fps: int, duration_s: float, first_pts: float):
    """Yield RGB uint8 frames at t = i/fps (sample-and-hold of the source frame on screen at t)."""
    import av

    n_out = max(1, int(Fraction(str(duration_s)) * fps))  # frames at 0, 1/fps, ... < duration
    i, held = 0, None
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        for f in c.decode(s):
            t = float(f.pts * s.time_base) - first_pts
            while i < n_out and i / fps < t and held is not None:
                yield held
                i += 1
            held = f.to_ndarray(format="rgb24")
            if i >= n_out:
                break
    while i < n_out and held is not None:
        yield held
        i += 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="output root of benchmark.wgo_prepare")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--subset", default=None)
    ap.add_argument("--episodes", type=int, default=0, help="first N episodes per subset (smoke test)")
    ap.add_argument("--threads", type=int, default=4, help="image writer threads")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    segs = read_jsonl(args.root / "segments.jsonl")
    eps: dict[str, dict] = {}
    for s in segs:
        eps.setdefault(s["episode_id"], {"subset": s["subset"], "video": s["video"], "task": s.get("task") or ""})
    by_subset: dict[str, list[str]] = defaultdict(list)
    for ep, m in sorted(eps.items()):
        if args.subset in (None, m["subset"]):
            by_subset[m["subset"]].append(ep)

    groups: dict[tuple, list[tuple[str, dict]]] = defaultdict(list)
    for subset, ids in sorted(by_subset.items()):
        if args.episodes:
            ids = ids[: args.episodes]
        for ep in ids:
            meta = probe(args.root / eps[ep]["video"])
            groups[(subset, meta["width"], meta["height"])].append((ep, meta))
    print(f"LEROBOT|{sum(len(v) for v in groups.values())} episodes in {len(groups)} datasets", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    for (subset, w, h), items in sorted(groups.items()):
        name = f"wgo-{subset}-{w}x{h}"
        root = args.out / name
        if (root / "episode_map.json").exists():
            print(f"LEROBOT|{name} exists, skipped", flush=True)
            continue
        shutil.rmtree(root, ignore_errors=True)  # partial run
        features = {
            CAM: {"dtype": "video", "shape": (h, w, 3), "names": ["height", "width", "channels"]},
            "observation.state": {"dtype": "float32", "shape": (1,), "names": ["dummy"]},
            "action": {"dtype": "float32", "shape": (1,), "names": ["dummy"]},
        }
        ds = LeRobotDataset.create(repo_id=f"egolabel/{name}", fps=args.fps, features=features, root=root,
                                   use_videos=True, video_backend="pyav", image_writer_threads=args.threads)
        zero = np.zeros((1,), np.float32)
        ep_map = []
        t0 = time.time()
        for k, (ep, meta) in enumerate(items):
            n = 0
            for frame in resampled_frames(args.root / eps[ep]["video"], args.fps, meta["duration_s"], meta["first_pts"]):
                ds.add_frame({CAM: frame, "observation.state": zero, "action": zero, "task": eps[ep]["task"]})
                n += 1
            ds.save_episode()
            ep_map.append({"episode_index": k, "episode_id": ep, "subset": subset, "n_frames": n, "fps": args.fps,
                           "source_fps": meta["source_fps"], "source_frames": meta["frames"],
                           "source_duration_s": meta["duration_s"], "task": eps[ep]["task"]})
        ds.finalize()
        (root / "episode_map.json").write_text(json.dumps({"dataset": name, "subset": subset, "fps": args.fps,
                                                           "camera_key": CAM, "episodes": ep_map}, indent=1))
        print(f"LEROBOT|{name}: {len(items)} episodes, {sum(e['n_frames'] for e in ep_map)} frames, "
              f"{time.time() - t0:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
