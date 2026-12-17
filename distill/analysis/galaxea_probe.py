"""Look inside a few Galaxea Open-World archives before writing the segment extractor.

    python distill/analysis/galaxea_probe.py --out /work/data/sources/galaxea/probe --n-archives 2

The dataset is 227 task-level `lerobot/*.tar.gz` archives (LeRobot v2.1, AV1 video at 15 fps).
This script:
  1. lists every archive with its size (`archives.json`) and saves `lerobot_info.json`;
  2. streams the smallest archives (or those given with --archives) without storing them: keeps
     meta/*, the episode parquets and the first head-camera videos, and records every member;
  3. reports the annotation format: tasks file, per-frame `task_index` / `coarse_task_index` and
     the runs they form per episode (count, durations, example texts);
  4. checks that the head-camera AV1 video decodes with OpenCV and with the ffmpeg CLI, and that
     `benchmark.label.segment_frames` returns 5 frames for one subtask run.
Everything is written to --out/probe.json and printed in short.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

REPO = "OpenGalaxea/Galaxea-Open-World-Dataset"
HEAD = "observation.images.head_rgb"


def list_archives(repo: str) -> list[dict[str, Any]]:
    from huggingface_hub import HfApi
    out = []
    for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo="lerobot", expand=False):
        if getattr(f, "size", None) and f.path.endswith(".tar.gz"):
            out.append({"path": f.path, "gb": round(f.size / 1e9, 3)})
    return sorted(out, key=lambda r: r["gb"])


def stream_archive(repo: str, path: str, keep_dir: Path, n_videos: int) -> dict[str, Any]:
    """Read one tar.gz from the Hub as a stream; keep small files and a few head videos."""
    import requests
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    t = time.time()
    members, kept_videos, total = [], 0, 0
    with requests.get(hf_hub_url(repo, path, repo_type="dataset"), headers=build_hf_headers(),
                      stream=True, timeout=60) as r:
        r.raise_for_status()
        r.raw.decode_content = False
        with tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
            for m in tar:
                total += m.size
                members.append({"name": m.name, "size": m.size})
                if not m.isfile():
                    continue
                keep = ("/meta/" in f"/{m.name}" or m.name.endswith(".parquet")
                        or (HEAD in m.name and m.name.endswith(".mp4") and kept_videos < n_videos))
                if keep:
                    dest = keep_dir / m.name
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(m) as src, dest.open("wb") as dst:
                        shutil.copyfileobj(src, dst)
                    if m.name.endswith(".mp4"):
                        kept_videos += 1
    secs = time.time() - t
    return {"archive": path, "members": len(members), "bytes": total, "seconds": round(secs, 1),
            "mb_per_s": round(total / 2**20 / max(secs, 1e-6), 1),
            "by_kind": dict(Counter(kind(m["name"]) for m in members)),
            "first_members": members[:40]}


def kind(name: str) -> str:
    if name.endswith(".mp4"):
        cam = next((p for p in name.split("/") if p.startswith("observation.images.")), "?")
        return f"mp4:{cam}"
    return Path(name).suffix or "(dir or none)"


def runs(values: list[int]) -> list[tuple[int, int, int]]:
    """Contiguous runs (value, first frame, last frame) of a per-frame index."""
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((values[start], start, i - 1))
            start = i
    return out


def read_jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def annotation_report(root: Path) -> dict[str, Any]:
    import pandas as pd
    rep: dict[str, Any] = {}
    metas = sorted(root.rglob("meta"))
    if not metas:
        return {"error": "no meta folder"}
    meta = metas[0]
    rep["dataset_root"] = str(meta.parent.relative_to(root))
    rep["meta_files"] = sorted(p.name for p in meta.iterdir())
    info = json.loads((meta / "info.json").read_text()) if (meta / "info.json").exists() else {}
    rep["info"] = {k: v for k, v in info.items() if k != "features"}
    rep["features"] = {k: {kk: vv for kk, vv in v.items() if kk in ("dtype", "shape", "info")}
                       for k, v in info.get("features", {}).items()}
    for name in sorted(p.name for p in meta.glob("*.jsonl")):
        rows = read_jsonl(meta / name)
        rep[f"{name}:n"] = len(rows)
        rep[f"{name}:head"] = rows[:8]
    parquets = sorted(meta.parent.rglob("*.parquet"))
    rep["n_parquets"] = len(parquets)
    fps = info.get("fps", 15)
    run_stats = {"task_index": [], "coarse_task_index": []}
    examples = []
    for p in parquets[:30]:
        df = pd.read_parquet(p, columns=None)
        if "columns" not in rep:
            rep["columns"] = list(df.columns)
            small = [c for c in df.columns if not c.startswith(("observation", "action"))]
            rep["first_rows"] = df[small].head(3).astype(str).to_dict("records")
        for col in run_stats:
            if col in df.columns:
                rs = runs(df[col].astype(int).tolist())
                run_stats[col].append({"episode": p.stem, "frames": len(df), "n_runs": len(rs),
                                       "durations_s": [round((b - a + 1) / fps, 2) for _, a, b in rs]})
                if col == "task_index" and len(examples) < 3:
                    examples.append({"episode": p.stem, "runs": [(v, a, b) for v, a, b in rs][:15]})
    for col, eps in run_stats.items():
        if eps:
            d = [x for e in eps for x in e["durations_s"]]
            rep[f"{col}:runs"] = {"episodes": len(eps), "runs_per_episode_mean": round(statistics.mean(e["n_runs"] for e in eps), 2),
                                  "duration_s_median": statistics.median(d), "duration_s_p10": sorted(d)[len(d) // 10],
                                  "duration_s_p90": sorted(d)[9 * len(d) // 10], "episode_frames_mean": round(statistics.mean(e["frames"] for e in eps))}
    rep["task_index_examples"] = examples
    return rep


def decode_report(root: Path) -> dict[str, Any]:
    rep: dict[str, Any] = {}
    vids = sorted(root.rglob("*.mp4"))
    if not vids:
        return {"error": "no head video kept"}
    v = vids[0]
    rep["video"] = str(v.relative_to(root))
    rep["ffmpeg"] = shutil.which("ffmpeg") is not None
    if rep["ffmpeg"]:
        pr = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                             "stream=codec_name,width,height,r_frame_rate,nb_frames", "-of", "json", str(v)],
                            capture_output=True, text=True)
        rep["ffprobe"] = pr.stdout.strip() or pr.stderr.strip()[:500]
        tmp = root / "ffmpeg_test.jpg"
        r = subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", "2", "-i", str(v), "-frames:v", "1", str(tmp)],
                           capture_output=True, text=True)
        rep["ffmpeg_decode_ok"] = tmp.exists() and tmp.stat().st_size > 0
        rep["ffmpeg_err"] = r.stderr[:300]
    import cv2
    cap = cv2.VideoCapture(str(v))
    ok, frame = cap.read()
    rep["cv2_opened"] = cap.isOpened()
    rep["cv2_read_ok"] = bool(ok)
    rep["cv2_frame_shape"] = list(frame.shape) if ok else None
    rep["cv2_frame_count"] = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    rep["cv2_build_ffmpeg"] = "FFMPEG:                      YES" in cv2.getBuildInformation() or "FFMPEG: YES" in cv2.getBuildInformation().replace(" ", "")
    cap.release()
    try:
        from benchmark.label import segment_frames
        frames = segment_frames(v, 1.0, 4.0, 5, 640, 85)
        rep["segment_frames_n"] = len(frames)
        rep["segment_frames_kb"] = [round(len(f) / 1024) for f in frames]
    except Exception as exc:  # noqa: BLE001
        rep["segment_frames_error"] = str(exc)[:300]
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n-archives", type=int, default=2, help="how many of the smallest archives to stream")
    ap.add_argument("--archives", nargs="*", default=None, help="archive paths to stream instead")
    ap.add_argument("--n-videos", type=int, default=2)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    archives = list_archives(a.repo)
    (a.out / "archives.json").write_text(json.dumps(archives, indent=1))
    gb = [x["gb"] for x in archives]
    result: dict[str, Any] = {"n_archives": len(archives), "total_gb": round(sum(gb), 1),
                              "gb_min": min(gb), "gb_median": statistics.median(gb), "gb_max": max(gb),
                              "n_tasks_by_name": len({x["path"].split("/")[-1].rsplit("_", 2)[0] for x in archives})}
    try:
        info = Path(hf_hub_download(a.repo, "lerobot_info.json", repo_type="dataset")).read_text()
        (a.out / "lerobot_info.json").write_text(info)
        result["lerobot_info_head"] = info[:3000]
    except Exception as exc:  # noqa: BLE001
        result["lerobot_info_error"] = str(exc)[:300]

    chosen = a.archives or [x["path"] for x in archives[:a.n_archives]]
    result["probed"] = []
    for path in chosen:
        keep = a.out / "keep" / Path(path).name.removesuffix(".tar.gz")
        print(f"PROBE|streaming {path}", flush=True)
        s = stream_archive(a.repo, path, keep, a.n_videos)
        s["annotations"] = annotation_report(keep)
        s["decode"] = decode_report(keep)
        result["probed"].append(s)
        print(f"PROBE|{path}: {s['members']} members, {s['bytes'] / 1e9:.2f} GB in {s['seconds']} s ({s['mb_per_s']} MiB/s)", flush=True)
    (a.out / "probe.json").write_text(json.dumps(result, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(result, indent=1, ensure_ascii=False, default=str)[:20000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
