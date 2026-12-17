"""Build HD-EPIC train/val/test segments: one segment per annotated narration (action), labeled
with the containing activity's high_level_activity_label as "task". Never changes a segment
boundary or label/task text -- only drops rows per the filters below, and subsamples within a
split to hit the target size and the <=15% short-segment cap.

    python hdepic_segments.py --annotations-dir <hd-epic-annotations clone> \
        --video-durations <hd_epic_video_durations.tsv> --seed 0 \
        --out-train train.jsonl --out-val val.jsonl --out-test test.jsonl \
        --n-train 20000 --n-val 1000 --n-test 1500 [--filter-report report.json]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
from hd_epic_stats import load_hdepic_narrations, load_recipe_timestamps, load_video_durations  # noqa: E402

TRAIN_PARTICIPANTS = ["P01", "P02", "P04", "P05", "P06", "P07", "P08"]
VAL_PARTICIPANTS = ["P09"]
TEST_PARTICIPANTS = ["P03"]

MIN_DURATION = 0.5
SHORT_LO = 0.5
SHORT_HI = 1.0
MAX_SHORT_FRAC = 0.15


def drop_bad_activity_rows(activities: pd.DataFrame, video_durations: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """An activity row is bad if its video_id is unknown (e.g. a typo) or its end_time < start_time."""
    bad_video = ~activities["video_id"].isin(video_durations.keys())
    bad_times = activities["end_time"] < activities["start_time"]
    bad = bad_video | bad_times
    return activities[~bad].copy(), activities[bad].copy()


def assign_activity(video_id: str, seg_start: float, seg_end: float,
                     activities_by_video: dict[str, pd.DataFrame]) -> int | None:
    """Index into the activities df of the activity containing the segment's midpoint. Ties broken
    by largest overlap with [seg_start, seg_end], then by earliest start_time. None if no activity
    contains the midpoint."""
    acts = activities_by_video.get(video_id)
    if acts is None or len(acts) == 0:
        return None
    mid = (seg_start + seg_end) / 2
    containing = acts[(acts["start_time"] <= mid) & (mid <= acts["end_time"])]
    if len(containing) == 0:
        return None
    if len(containing) == 1:
        return containing.index[0]
    overlap = (np.minimum(seg_end, containing["end_time"]) - np.maximum(seg_start, containing["start_time"])).clip(lower=0)
    best = overlap.max()
    tied = containing[overlap == best]
    return tied.sort_values("start_time").index[0]


def build_raw_segments(narrations: pd.DataFrame, activities: pd.DataFrame) -> pd.DataFrame:
    activities_by_video = {vid: g for vid, g in activities.groupby("video_id")}
    rows = []
    for _, r in narrations.iterrows():
        idx = assign_activity(r["video_id"], float(r["start_timestamp"]), float(r["end_timestamp"]), activities_by_video)
        task = activities.loc[idx, "high_level_activity_label"] if idx is not None else None
        rows.append({
            "unique_narration_id": r["unique_narration_id"],
            "participant_id": r["participant_id"],
            "video_id": r["video_id"],
            "start_sec": float(r["start_timestamp"]),
            "end_sec": float(r["end_timestamp"]),
            "label": str(r["narration"]).strip(),
            "task": task,
        })
    return pd.DataFrame(rows)


def filter_segments(df: pd.DataFrame, video_durations: dict[str, float]) -> tuple[pd.DataFrame, dict[str, int]]:
    reasons: dict[str, int] = {}
    n0 = len(df)
    df = df[df["video_id"].isin(video_durations.keys())].copy()
    reasons["video_missing"] = n0 - len(df)
    n0 = len(df)

    df["video_duration"] = df["video_id"].map(video_durations)
    df = df[df["start_sec"] < df["end_sec"]].copy()
    reasons["start_ge_end"] = n0 - len(df)
    n0 = len(df)

    df = df[df["end_sec"] <= df["video_duration"]].copy()
    reasons["beyond_video_length"] = n0 - len(df)
    n0 = len(df)

    df["duration"] = df["end_sec"] - df["start_sec"]
    df = df[df["duration"] >= MIN_DURATION].copy()
    reasons["too_short"] = n0 - len(df)
    n0 = len(df)

    df = df[df["label"] != ""].copy()
    reasons["empty_label"] = n0 - len(df)
    n0 = len(df)

    df = df[df["task"].notna()].copy()
    reasons["no_matching_activity"] = n0 - len(df)
    n0 = len(df)

    return df, reasons


def largest_remainder_round(weights: pd.Series, total: int) -> dict[str, int]:
    if total <= 0 or weights.sum() == 0:
        return {k: 0 for k in weights.index}
    raw = weights / weights.sum() * total
    floor_vals = np.floor(raw).astype(int)
    remainder = int(total - floor_vals.sum())
    frac = raw - floor_vals
    order = frac.sort_values(ascending=False).index
    result = floor_vals.to_dict()
    for i in range(max(remainder, 0)):
        result[order[i % len(order)]] += 1
    return {str(k): int(v) for k, v in result.items()}


def allocate_with_capacity(weights: pd.Series, total: int, capacities: dict[str, int]) -> dict[str, int]:
    """Proportional allocation that never exceeds a participant's available pool size; any
    shortfall is redistributed proportionally among participants with remaining capacity."""
    remaining_total = total
    remaining_weights = weights.copy()
    result = {k: 0 for k in weights.index}
    for _ in range(len(weights) + 1):
        if remaining_total <= 0 or remaining_weights.sum() == 0:
            break
        alloc = largest_remainder_round(remaining_weights, remaining_total)
        changed = False
        for k, v in alloc.items():
            cap_left = capacities[k] - result[k]
            take = min(v, cap_left)
            result[k] += take
            remaining_total -= take
            if take < v:
                changed = True
            if capacities[k] - result[k] <= 0:
                remaining_weights = remaining_weights.drop(k, errors="ignore")
        if not changed:
            break
    return result


def sample_split_capped(df: pd.DataFrame, participants: list[str], n_total: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    pool = df[df["participant_id"].isin(participants)]
    hours = pool.groupby("participant_id")["duration"].sum()
    capacities = pool.groupby("participant_id").size().to_dict()
    counts = allocate_with_capacity(hours, min(n_total, len(pool)), capacities)

    chosen: list[int] = []
    for p, n_p in counts.items():
        if n_p <= 0:
            continue
        sub = pool[pool["participant_id"] == p]
        short_sub = sub[(sub["duration"] >= SHORT_LO) & (sub["duration"] < SHORT_HI)]
        long_sub = sub[~sub.index.isin(short_sub.index)]
        n_short = min(int(n_p * MAX_SHORT_FRAC), len(short_sub))
        n_long = n_p - n_short
        if n_long > len(long_sub):
            n_long = len(long_sub)
            n_short = min(n_p - n_long, len(short_sub))
        chosen.extend(rng.sample(list(short_sub.index), n_short) if n_short else [])
        chosen.extend(rng.sample(list(long_sub.index), n_long) if n_long else [])
    return df.loc[chosen].copy()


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


def to_schema_rows(df: pd.DataFrame, split: str) -> list[dict[str, Any]]:
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "segment_id": f"hdepic/{r['video_id']}/{r['unique_narration_id']}",
            "source": "hdepic",
            "episode_id": r["video_id"],
            "group_id": r["participant_id"],
            "video": f"videos/hdepic/{r['video_id']}.mp4",
            "start_sec": round(float(r["start_sec"]), 3),
            "end_sec": round(float(r["end_sec"]), 3),
            "duration": round(float(r["duration"]), 3),
            "task": r["task"],
            "label": r["label"],
            "length_bucket": length_bucket(r["duration"]),
            "split": split,
            "src": {"unique_narration_id": r["unique_narration_id"]},
        })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--annotations-dir", type=Path, required=True)
    ap.add_argument("--video-durations", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-val", type=int, default=1000)
    ap.add_argument("--n-test", type=int, default=1500)
    ap.add_argument("--out-train", type=Path, required=True)
    ap.add_argument("--out-val", type=Path, required=True)
    ap.add_argument("--out-test", type=Path, required=True)
    ap.add_argument("--filter-report", type=Path, default=None)
    args = ap.parse_args()

    video_durations = load_video_durations(args.video_durations)
    narrations = load_hdepic_narrations(args.annotations_dir)
    activities_raw = load_recipe_timestamps(args.annotations_dir, video_durations)
    activities, bad_activities = drop_bad_activity_rows(activities_raw, video_durations)

    raw = build_raw_segments(narrations, activities)
    filtered, reasons = filter_segments(raw, video_durations)

    train = sample_split_capped(filtered, TRAIN_PARTICIPANTS, args.n_train, args.seed)
    val = sample_split_capped(filtered, VAL_PARTICIPANTS, args.n_val, args.seed)
    test = sample_split_capped(filtered, TEST_PARTICIPANTS, args.n_test, args.seed)

    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    args.out_train.write_text("\n".join(json.dumps(r) for r in to_schema_rows(train, "train")) + "\n")
    args.out_val.write_text("\n".join(json.dumps(r) for r in to_schema_rows(val, "val")) + "\n")
    args.out_test.write_text("\n".join(json.dumps(r) for r in to_schema_rows(test, "test")) + "\n")

    report = {
        "n_narrations_total": int(len(narrations)),
        "n_activities_total": int(len(activities_raw)),
        "n_bad_activity_rows_dropped": int(len(bad_activities)),
        "bad_activity_rows": bad_activities.to_dict("records"),
        "n_raw_segments": int(len(raw)),
        "filter_funnel": reasons,
        "n_eligible_after_filters": int(len(filtered)),
        "n_train": int(len(train)),
        "n_val": int(len(val)),
        "n_test": int(len(test)),
        "short_frac": {
            "train": round(float(((train["duration"] >= SHORT_LO) & (train["duration"] < SHORT_HI)).mean()), 4) if len(train) else None,
            "val": round(float(((val["duration"] >= SHORT_LO) & (val["duration"] < SHORT_HI)).mean()), 4) if len(val) else None,
            "test": round(float(((test["duration"] >= SHORT_LO) & (test["duration"] < SHORT_HI)).mean()), 4) if len(test) else None,
        },
    }
    if args.filter_report:
        args.filter_report.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps({k: v for k, v in report.items() if k != "bad_activity_rows"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
