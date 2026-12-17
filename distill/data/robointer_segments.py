"""Build RoboInter (DROID) candidate segments from the downloaded parquet chunks: one row per
quality-passing substask (time_clip segment), for a single randomly-chosen camera view per
episode root (fixed seed; both views carry identical annotation). Never changes a time_clip
boundary or substask/instruction text -- only drops rows/roots per the filters below. Does not
pick train/val membership or touch video files; build_splits.py does that once it can see HD-EPIC
candidates too.

    python robointer_segments.py --parquet-root <dir with chunk-NNN/episode_NNNNNN.parquet subdirs> \
        --range-nop range_nop_droid_all.json --exclude-json wgo_robointer_episodes.json \
        --fps 10.0 --seed 0 --out candidates.jsonl [--filter-report report.json]

Scans ~20k parquet files; run it as a batch CPU job rather than on a shared interactive machine.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Any

import pandas as pd

CAMERA_VIEWS = ["exterior_image_1_left", "exterior_image_2_left"]
MIN_DURATION = 0.5
JUNK_INSTRUCTIONS = {"invalid", "none"}  # exact spec: drop episode if instruction_add is invalid/none
JUNK_SUBSTASKS = {"empty", "no action"}  # exact spec: drop segment if substask is empty/no action


def discover_chunks(parquet_root: Path) -> list[Path]:
    return sorted(p for p in parquet_root.glob("chunk-*") if p.is_dir())


def parse_time_clip(s: Any) -> list[tuple[int, int]] | None:
    try:
        segs = json.loads(s)
        return [(int(a), int(b)) for a, b in segs]
    except (json.JSONDecodeError, TypeError, ValueError):
        return None


def index_roots(chunk_dirs: list[Path]) -> dict[str, dict[str, tuple[int, int]]]:
    """root -> {camera_view: (chunk_index, episode_index)}, from just episode_name/camera_view."""
    index: dict[str, dict[str, tuple[int, int]]] = {}
    for chunk_dir in chunk_dirs:
        chunk_idx = int(re.search(r"chunk-(\d+)", chunk_dir.name).group(1))
        for f in sorted(chunk_dir.glob("episode_*.parquet")):
            df = pd.read_parquet(f, columns=["episode_name", "camera_view", "episode_index"])
            if len(df) == 0:
                continue
            episode_name = df["episode_name"].iloc[0]
            camera_view = df["camera_view"].iloc[0]
            episode_index = int(df["episode_index"].iloc[0])
            root = episode_name[: -(len(camera_view) + 1)]
            index.setdefault(root, {})[camera_view] = (chunk_idx, episode_index)
    return index


def choose_camera_per_root(roots: dict[str, dict[str, tuple[int, int]]], seed: int) -> dict[str, str]:
    rng = random.Random(seed)
    chosen = {}
    for root in sorted(roots):
        available = [v for v in CAMERA_VIEWS if v in roots[root]]
        if not available:
            continue
        chosen[root] = rng.choice(available) if len(available) > 1 else available[0]
    return chosen


def read_chosen_substasks(parquet_root: Path, roots: dict[str, dict[str, tuple[int, int]]],
                           chosen_camera: dict[str, str]) -> tuple[pd.DataFrame, dict[str, int]]:
    cols = [
        "frame_index", "episode_name", "camera_view", "episode_index",
        "annotation.time_clip", "annotation.substask", "annotation.instruction_add",
        "Q_annotation.substask",
    ]
    rows: list[dict[str, Any]] = []
    reasons = {"missing_file": 0, "bad_time_clip": 0}
    for root, camera in chosen_camera.items():
        chunk_idx, episode_index = roots[root][camera]
        f = parquet_root / f"chunk-{chunk_idx:03d}" / f"episode_{episode_index:06d}.parquet"
        if not f.exists():
            reasons["missing_file"] += 1
            continue
        df = pd.read_parquet(f, columns=cols)
        n_frames = int(df["frame_index"].max()) + 1
        segments = parse_time_clip(df["annotation.time_clip"].iloc[0])
        if segments is None:
            reasons["bad_time_clip"] += 1
            continue
        instruction = str(df["annotation.instruction_add"].iloc[0])
        by_frame = df.set_index("frame_index")
        for seg_i, (start, end) in enumerate(segments):
            start_c = max(0, min(start, n_frames - 1))
            r = by_frame.loc[start_c]
            rows.append({
                "root": root, "camera_view": camera, "chunk": chunk_idx, "episode_index": episode_index,
                "seg_index": seg_i, "instruction": instruction, "substask": r["annotation.substask"],
                "quality": r["Q_annotation.substask"], "start_frame": int(start), "end_frame": int(end),
                "n_episode_frames": n_frames,
            })
    return pd.DataFrame(rows), reasons


def filter_candidates(sub: pd.DataFrame, exclude_roots: set[str], fps: float) -> tuple[pd.DataFrame, dict[str, int]]:
    reasons: dict[str, int] = {}
    n0 = len(sub)

    sub = sub[~sub["root"].isin(exclude_roots)].copy()
    reasons["excluded_root"] = n0 - len(sub)
    n0 = len(sub)

    sub = sub[sub["instruction"].str.strip().str.lower().isin(JUNK_INSTRUCTIONS) == False].copy()  # noqa: E712
    reasons["junk_instruction"] = n0 - len(sub)
    n0 = len(sub)

    sub = sub[sub["substask"].str.strip().str.lower().isin(JUNK_SUBSTASKS) == False].copy()  # noqa: E712
    reasons["junk_substask"] = n0 - len(sub)
    n0 = len(sub)

    # start_sec = start_f / fps, end_sec = end_f / fps (so this round-trips exactly
    # through benchmark.label.sample_indices back to (start_f, end_f) -- see test_robointer_segments.py)
    sub["duration"] = (sub["end_frame"] - sub["start_frame"]) / fps
    sub = sub[sub["duration"] >= MIN_DURATION].copy()
    reasons["too_short"] = n0 - len(sub)
    n0 = len(sub)

    # episode-level quality filter: every substask of a root must be Primary/Secondary
    q_ok_roots = sub.groupby("root")["quality"].apply(lambda s: set(s) <= {"Primary", "Secondary"})
    bad_roots = set(q_ok_roots[~q_ok_roots].index)
    sub = sub[~sub["root"].isin(bad_roots)].copy()
    reasons["quality_not_all_rated"] = n0 - len(sub)
    n0 = len(sub)

    return sub, reasons


def length_bucket(duration: float) -> str:
    if duration < 1:
        return "<1s"
    if duration < 2:
        return "1-2s"
    if duration < 5:
        return "2-5s"
    if duration < 15:
        return "5-15s"
    return ">15s"


def to_schema_rows(df: pd.DataFrame, fps: float) -> list[dict[str, Any]]:
    rows = []
    for _, r in df.iterrows():
        start_sec = r["start_frame"] / fps
        end_sec = r["end_frame"] / fps
        rows.append({
            "segment_id": f"robointer/{r['root']}_{r['camera_view']}/{r['seg_index']:02d}",
            "source": "robointer",
            "episode_id": f"{r['root']}_{r['camera_view']}",
            "group_id": r["root"],
            "video": f"videos/robointer/chunk-{r['chunk']:03d}/episode_{r['episode_index']:06d}.mp4",
            "start_sec": round(float(start_sec), 3),
            "end_sec": round(float(end_sec), 3),
            "duration": round(float(r["duration"]), 3),
            "task": r["instruction"],
            "label": r["substask"],
            "length_bucket": length_bucket(r["duration"]),
            "split": None,
            "src": {
                "episode_index": int(r["episode_index"]), "camera_view": r["camera_view"],
                "substask_index": int(r["seg_index"]), "chunk": int(r["chunk"]),
            },
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parquet-root", type=Path, required=True)
    ap.add_argument("--range-nop", type=Path, required=True)
    ap.add_argument("--exclude-json", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--filter-report", type=Path, default=None)
    args = ap.parse_args()

    exclude_roots = set(json.loads(args.exclude_json.read_text())["exclude_droid_episodes"])

    chunk_dirs = discover_chunks(args.parquet_root)
    roots = index_roots(chunk_dirs)
    chosen_camera = choose_camera_per_root(roots, args.seed)
    sub, read_reasons = read_chosen_substasks(args.parquet_root, roots, chosen_camera)
    filtered, filter_reasons = filter_candidates(sub, exclude_roots, args.fps)

    rows = to_schema_rows(filtered, args.fps)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    report = {
        "chunks_used": [int(re.search(r"chunk-(\d+)", d.name).group(1)) for d in chunk_dirs],
        "n_roots_indexed": len(roots),
        "n_roots_with_both_views": sum(1 for v in roots.values() if len(v) == 2),
        "n_raw_substasks_read": int(len(sub)),
        "read_funnel": read_reasons,
        "filter_funnel": filter_reasons,
        "n_candidates": int(len(filtered)),
        "n_roots_remaining": int(filtered["root"].nunique()) if len(filtered) else 0,
    }
    if args.filter_report:
        args.filter_report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
