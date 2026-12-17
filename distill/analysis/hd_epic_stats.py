"""Statistics on HD-EPIC (and, for comparison, EPIC-KITCHENS-100) used to decide whether HD-EPIC can
replace EPIC-100 as the human-video source for training.

    python hd_epic_stats.py \
        --hdepic-annotations /path/to/hd-epic-annotations \
        --hdepic-durations hd_epic_video_durations.tsv \
        --epic100-train /path/to/EPIC_100_train.csv \
        --epic100-val /path/to/EPIC_100_validation.csv \
        --out report_data.json

Does not read or compare against any WGO-Bench statistics; this script's only point of comparison is
EPIC-100. Reads HD-EPIC's own `HD_EPIC_Narrations.pkl` and `high-level/` CSV/JSON files (annotation
only, no HD-EPIC video is read here -- see hd_epic_video_durations.tsv's own header comment for how
video durations were obtained separately) and EPIC-100's own `EPIC_100_train.csv` /
`EPIC_100_validation.csv` (annotation only, no EPIC-100 video).

Prints one JSON object with every number this analysis needed, to stdout.
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BUCKETS = [("<1s", 0.0, 1.0), ("1-2s", 1.0, 2.0), ("2-5s", 2.0, 5.0), ("5-15s", 5.0, 15.0), (">15s", 15.0, float("inf"))]


# --------------------------------------------------------------------------- loading


def parse_hms(s: str) -> float:
    """"HH:MM:SS.sss" -> seconds, as used by EPIC-100's start/stop timestamp columns."""
    h, m, sec = s.split(":")
    return int(h) * 3600 + int(m) * 60 + float(sec)


def load_hdepic_narrations(annotations_dir: Path) -> pd.DataFrame:
    df = pd.read_pickle(annotations_dir / "narrations-and-action-segments" / "HD_EPIC_Narrations.pkl")
    df["duration"] = df["end_timestamp"] - df["start_timestamp"]
    return df


def load_epic100(train_csv: Path, val_csv: Path) -> pd.DataFrame:
    df = pd.concat([pd.read_csv(train_csv), pd.read_csv(val_csv)], ignore_index=True)
    df["start_timestamp"] = df["start_timestamp"].map(parse_hms)
    df["stop_timestamp"] = df["stop_timestamp"].map(parse_hms)
    df["duration"] = df["stop_timestamp"] - df["start_timestamp"]
    return df


def load_video_durations(tsv_path: Path) -> dict[str, float]:
    """video_id -> duration in seconds, from a TSV of `path\\tok\\tfps\\tnframes\\tduration_s` rows
    (see hd_epic_video_durations.tsv), one row per HD-EPIC video. Produced once by probing each
    video's container metadata over HTTPS range requests (duration = nframes / fps); no video content
    was downloaded to produce this file, only header metadata.
    """
    out: dict[str, float] = {}
    for line in Path(tsv_path).read_text().splitlines():
        if not line.strip():
            continue
        path, ok, _fps, _n, dur = line.split("\t")
        if ok == "True":
            out[Path(path).stem] = float(dur)
    return out


# --------------------------------------------------------------------------- generic duration stats


def duration_stats(durations: Any) -> dict[str, Any] | None:
    arr = np.asarray(list(durations), dtype=float)
    if len(arr) == 0:
        return None
    buckets = {name: int(((arr >= lo) & (arr < hi)).sum()) for name, lo, hi in BUCKETS}
    return {
        "n": int(len(arr)),
        "min": round(float(arr.min()), 3),
        "p10": round(float(np.percentile(arr, 10)), 3),
        "p25": round(float(np.percentile(arr, 25)), 3),
        "median": round(float(np.percentile(arr, 50)), 3),
        "p75": round(float(np.percentile(arr, 75)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(arr.max()), 3),
        "mean": round(float(arr.mean()), 3),
        "buckets": buckets,
    }


# --------------------------------------------------------------------------- section 4: consecutive actions


def consecutive_action_stats(
    df: pd.DataFrame,
    video_col: str,
    start_col: str,
    end_col: str,
    video_durations: dict[str, float] | None = None,
    hands_col: str | None = None,
) -> dict[str, Any]:
    overlap_lengths: list[float] = []
    gap_buckets: Counter[str] = Counter()
    n_gaps = 0
    covered_total = 0.0
    duration_total = 0.0
    two_hand_count = 0
    n_actions_total = 0
    n_videos_with_duration = 0

    for vid, g in df.groupby(video_col):
        g = g.sort_values(start_col)
        starts = g[start_col].to_numpy(dtype=float)
        ends = g[end_col].to_numpy(dtype=float)
        n_actions_total += len(starts)

        merged: list[list[float]] = []
        for s, e in zip(starts, ends):
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        covered_total += sum(e - s for s, e in merged)

        if video_durations is not None and vid in video_durations:
            duration_total += video_durations[vid]
            n_videos_with_duration += 1
        elif len(starts):
            duration_total += float(ends.max() - starts.min())  # fallback: span of first..last action

        for i in range(len(starts) - 1):
            gap = starts[i + 1] - ends[i]
            n_gaps += 1
            if gap < 0:
                overlap_lengths.append(-gap)
            elif gap <= 1:
                gap_buckets["<=1s"] += 1
            elif gap <= 5:
                gap_buckets["1-5s"] += 1
            else:
                gap_buckets[">5s"] += 1

        if hands_col is not None and hands_col in g.columns:
            two_hand_count += int(g[hands_col].apply(lambda h: isinstance(h, list) and "both hands" in h).sum())

    return {
        "n_actions": n_actions_total,
        "n_videos": int(df[video_col].nunique()),
        "n_videos_with_real_duration": n_videos_with_duration,
        "n_consecutive_pairs": n_gaps,
        "n_overlaps": len(overlap_lengths),
        "overlap_rate": round(len(overlap_lengths) / n_gaps, 4) if n_gaps else None,
        "overlap_length_stats": duration_stats(overlap_lengths),
        "gap_buckets": dict(gap_buckets),
        "gap_rate": {k: round(v / n_gaps, 4) for k, v in gap_buckets.items()} if n_gaps else {},
        "coverage_fraction": round(covered_total / duration_total, 4) if duration_total else None,
        "coverage_basis": "real video duration" if video_durations is not None else "span of first..last action (no true video duration available)",
        "two_hand_count": two_hand_count if hands_col else None,
        "two_hand_rate": round(two_hand_count / n_actions_total, 4) if hands_col and n_actions_total else None,
    }


# --------------------------------------------------------------------------- section 4: label style


_HAND_PHRASES = ["left hand", "right hand", "both hands", "with my"]


def label_style_stats(narrations: list[str], seed: int = 0) -> dict[str, Any]:
    word_counts = np.array([len(n.split()) for n in narrations])
    lowered = [n.strip().lower() for n in narrations]

    def rate(substr: str) -> float:
        return round(sum(substr in n for n in lowered) / len(lowered), 4)

    by_clause = round(sum(bool(re.search(r"\bby\b", n)) for n in lowered) / len(lowered), 4)
    so_that_clause = round(sum("so that" in n for n in lowered) / len(lowered), 4)

    verb_words = Counter()
    noun_words = Counter()

    rng = random.Random(seed)
    sample = rng.sample(narrations, min(30, len(narrations)))

    return {
        "n": len(narrations),
        "word_count_median": float(np.median(word_counts)),
        "word_count_p90": float(np.percentile(word_counts, 90)),
        "rate_left_hand": rate("left hand"),
        "rate_right_hand": rate("right hand"),
        "rate_both_hands": rate("both hands"),
        "rate_with_my": rate("with my"),
        "rate_by_clause": by_clause,
        "rate_so_that_clause": so_that_clause,
        "sample_30_seed0": sample,
    }


def starts_with_verb_rate(df: pd.DataFrame, narration_col: str, verbs_col: str) -> float:
    """Share of rows whose narration's first word matches (case-insensitively) one of the row's own
    extracted verbs -- i.e. the sentence opens with an imperative verb rather than e.g. a subject or
    adverb."""
    n_ok = 0
    for narration, verbs in zip(df[narration_col], df[verbs_col]):
        first = re.sub(r"[^a-zA-Z]", "", narration.strip().split()[0]).lower() if narration.strip() else ""
        verb_set = {re.sub(r"[^a-zA-Z]", "", str(v)).lower() for v in (verbs or [])}
        if first and first in verb_set:
            n_ok += 1
    return round(n_ok / len(df), 4) if len(df) else 0.0


def top_n(counter_input: list[str], n: int = 20) -> list[tuple[str, int]]:
    return Counter(counter_input).most_common(n)


# --------------------------------------------------------------------------- section 5: high-level


def load_recipe_timestamps(annotations_dir: Path, video_durations: dict[str, float]) -> pd.DataFrame:
    """PXX_recipe_timestamps.csv files, concatenated. `end_time` holds the literal string "end" for an
    activity that runs to the end of its video (not documented in the README); resolved here to that
    video's real duration from `video_durations` so every end_time is numeric.
    """
    frames = []
    for p in sorted((annotations_dir / "high-level" / "activities").glob("P*_recipe_timestamps.csv")):
        frames.append(pd.read_csv(p))
    df = pd.concat(frames, ignore_index=True)
    mapped_duration = df["video_id"].map(video_durations)
    df["end_time"] = pd.to_numeric(df["end_time"], errors="coerce").fillna(mapped_duration).astype(float)
    df["start_time"] = df["start_time"].astype(float)
    return df


def load_complete_recipes(annotations_dir: Path) -> dict[str, Any]:
    return json.loads((annotations_dir / "high-level" / "complete_recipes.json").read_text())


def step_prep_segments(recipes: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Flatten every (video, start, end) segment out of every capture's step_times / prep_times."""
    steps, preps = [], []
    for recipe_id, recipe in recipes.items():
        for capture in recipe.get("captures", []):
            for step_id, segs in capture.get("step_times", {}).items():
                for seg in segs:
                    steps.append({"recipe_id": recipe_id, "step_id": step_id, "video": seg["video"], "start": seg["start"], "end": seg["end"]})
            for step_id, segs in capture.get("prep_times", {}).items():
                for seg in segs:
                    preps.append({"recipe_id": recipe_id, "step_id": step_id, "video": seg["video"], "start": seg["start"], "end": seg["end"]})
    return steps, preps


def step_overlap_rate(segments: list[dict[str, Any]]) -> dict[str, Any]:
    by_video: dict[str, list[tuple[float, float]]] = {}
    for s in segments:
        by_video.setdefault(s["video"], []).append((s["start"], s["end"]))
    n_pairs = 0
    n_overlap = 0
    for vid, segs in by_video.items():
        segs = sorted(segs)
        for i in range(len(segs) - 1):
            n_pairs += 1
            if segs[i + 1][0] < segs[i][1]:
                n_overlap += 1
    return {"n_consecutive_pairs": n_pairs, "n_overlapping": n_overlap, "overlap_rate": round(n_overlap / n_pairs, 4) if n_pairs else None}


def action_step_membership(actions: pd.DataFrame, video_col: str, start_col: str, end_col: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    """For each action, whether it's fully inside exactly one step, inside >1 steps, or inside none."""
    steps_by_video: dict[str, list[tuple[float, float]]] = {}
    for s in steps:
        steps_by_video.setdefault(s["video"], []).append((s["start"], s["end"]))

    one, many, none_ = 0, 0, 0
    for vid, a_start, a_end in zip(actions[video_col], actions[start_col], actions[end_col]):
        hits = 0
        for s_start, s_end in steps_by_video.get(vid, []):
            if s_start <= a_start and a_end <= s_end:
                hits += 1
        if hits == 0:
            none_ += 1
        elif hits == 1:
            one += 1
        else:
            many += 1
    total = one + many + none_
    return {
        "n_actions": total,
        "in_exactly_one_step": one,
        "in_multiple_steps": many,
        "in_no_step": none_,
        "rate_in_exactly_one_step": round(one / total, 4) if total else None,
        "rate_in_multiple_steps": round(many / total, 4) if total else None,
        "rate_in_no_step": round(none_ / total, 4) if total else None,
    }


# --------------------------------------------------------------------------- section 6: segmentation rules


def rule_r1(actions: list[dict[str, Any]], min_dur: float = 0.5) -> list[dict[str, Any]]:
    """One segment per action. Drop actions < min_dur. Split overlaps at their midpoint. No gap filling."""
    by_video: dict[str, list[dict[str, Any]]] = {}
    for a in actions:
        by_video.setdefault(a["video"], []).append(dict(a))

    out = []
    for vid, acts in by_video.items():
        acts.sort(key=lambda a: a["start"])
        for i in range(len(acts) - 1):
            if acts[i]["end"] > acts[i + 1]["start"]:
                mid = (acts[i + 1]["start"] + acts[i]["end"]) / 2
                acts[i]["end"] = mid
                acts[i + 1]["start"] = mid
        for a in acts:
            if a["end"] - a["start"] >= min_dur:
                out.append(a)
    return out


def rule_r2(r1_segments: list[dict[str, Any]], max_gap: float = 1.0, max_total: float = 15.0) -> list[dict[str, Any]]:
    """R1, then merge runs of 2-3 consecutive same-video segments sharing a main noun, gap <= max_gap,
    combined duration <= max_total. Merged segments are not reused."""
    by_video: dict[str, list[dict[str, Any]]] = {}
    for a in r1_segments:
        by_video.setdefault(a["video"], []).append(dict(a))

    out = []
    for vid, segs in by_video.items():
        segs.sort(key=lambda a: a["start"])
        i = 0
        while i < len(segs):
            run = [segs[i]]
            j = i + 1
            while (
                j < len(segs)
                and len(run) < 3
                and segs[j]["main_noun"] == run[0]["main_noun"]
                and (segs[j]["start"] - run[-1]["end"]) <= max_gap
                and (segs[j]["end"] - run[0]["start"]) <= max_total
            ):
                run.append(segs[j])
                j += 1
            if len(run) > 1:
                out.append(
                    {
                        "video": vid,
                        "start": run[0]["start"],
                        "end": run[-1]["end"],
                        "main_noun": run[0]["main_noun"],
                        "merged": True,
                        "merged_from": [r["narration"] for r in run],
                        "merged_durations": [round(r["end"] - r["start"], 3) for r in run],
                    }
                )
            else:
                r = dict(run[0])
                r["merged"] = False
                out.append(r)
            i = j if len(run) > 1 else i + 1
    return out


def summarize_segments(segments: list[dict[str, Any]], task_lookup: dict[str, list[tuple[float, float]]] | None = None) -> dict[str, Any]:
    durations = [s["end"] - s["start"] for s in segments]
    merged = [s for s in segments if s.get("merged")]
    out: dict[str, Any] = {
        "n_segments": len(segments),
        "duration_stats": duration_stats(durations),
        "merge_rate": round(len(merged) / len(segments), 4) if segments else None,
        "n_merged": len(merged),
    }
    if task_lookup is not None:
        with_task = 0
        for s in segments:
            spans = task_lookup.get(s["video"], [])
            if any(sp[0] <= s["start"] and s["end"] <= sp[1] for sp in spans):
                with_task += 1
        out["task_attach_rate"] = round(with_task / len(segments), 4) if segments else None
    return out


# --------------------------------------------------------------------------- main


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdepic-annotations", type=Path, required=True)
    ap.add_argument("--hdepic-durations", type=Path, required=True)
    ap.add_argument("--epic100-train", type=Path, required=True)
    ap.add_argument("--epic100-val", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    hd = load_hdepic_narrations(args.hdepic_annotations)
    ek = load_epic100(args.epic100_train, args.epic100_val)
    video_durations = load_video_durations(args.hdepic_durations)

    report: dict[str, Any] = {}

    # --- section 4: action lengths + consecutive relationships + label style ---
    report["hdepic_action_duration"] = duration_stats(hd["duration"])
    report["hdepic_consecutive"] = consecutive_action_stats(hd, "video_id", "start_timestamp", "end_timestamp", video_durations, hands_col="hands")
    report["hdepic_label_style"] = label_style_stats(hd["narration"].str.strip().tolist(), seed=args.seed)
    report["hdepic_label_style"]["rate_starts_with_verb"] = starts_with_verb_rate(hd, "narration", "verbs")
    report["hdepic_top_verbs"] = top_n([v for row in hd["verbs"] for v in row], 20)
    report["hdepic_top_nouns"] = top_n([n for row in hd["nouns"] for n in row], 20)
    report["hdepic_main_actions_examples"] = hd["main_actions"].head(5).tolist()
    report["hdepic_pairs_examples"] = hd["pairs"].head(5).tolist()

    report["ek100_action_duration"] = duration_stats(ek["duration"])
    report["ek100_consecutive"] = consecutive_action_stats(ek, "video_id", "start_timestamp", "stop_timestamp", None)
    report["ek100_label_style"] = label_style_stats(ek["narration"].astype(str).str.strip().tolist(), seed=args.seed)

    # --- section 5: high-level ---
    recipe_ts = load_recipe_timestamps(args.hdepic_annotations, video_durations)
    recipes = load_complete_recipes(args.hdepic_annotations)
    steps, preps = step_prep_segments(recipes)

    report["high_level_activity_counts"] = recipe_ts["high_level_activity_label"].value_counts().head(30).to_dict()

    activity_dur = recipe_ts["end_time"] - recipe_ts["start_time"]
    bad_rows = recipe_ts[activity_dur.isna() | (activity_dur < 0)]
    report["high_level_activity_data_issues"] = {
        "n_rows_total": int(len(recipe_ts)),
        "n_nan_duration": int(activity_dur.isna().sum()),
        "n_negative_duration": int((activity_dur < 0).sum()),
        "bad_rows": bad_rows.assign(duration=activity_dur[bad_rows.index]).to_dict("records"),
    }
    clean = recipe_ts[~(activity_dur.isna() | (activity_dur < 0))]
    clean_dur = clean["end_time"] - clean["start_time"]

    background_mask = clean["recipe_id"].isna()
    bg_duration = clean_dur[background_mask].sum()
    total_duration = clean_dur.sum()
    report["high_level_background_fraction"] = round(bg_duration / total_duration, 4) if total_duration else None
    report["high_level_activity_duration_stats"] = duration_stats(clean_dur)
    report["step_duration_stats"] = duration_stats([s["end"] - s["start"] for s in steps])
    report["prep_duration_stats"] = duration_stats([p["end"] - p["start"] for p in preps])
    report["step_overlap"] = step_overlap_rate(steps)
    report["prep_overlap"] = step_overlap_rate(preps)

    action_membership = action_step_membership(hd, "video_id", "start_timestamp", "end_timestamp", steps)
    report["action_step_membership"] = action_membership

    report["n_recipes"] = len(recipes)
    report["recipe_step_text_examples"] = [v for r in list(recipes.values())[:5] for v in list(r["steps"].values())[:2]][:10]
    report["high_level_activity_examples"] = recipe_ts["high_level_activity_label"].dropna().drop_duplicates().head(10).tolist()

    # a 3-minute timeline for one video: activities, steps inside them, actions inside those
    example_video = recipe_ts["video_id"].iloc[0]
    acts_in_video = recipe_ts[recipe_ts["video_id"] == example_video]
    steps_in_video = [s for s in steps if s["video"] == example_video and s["start"] < 180]
    narrs_in_video = hd[(hd["video_id"] == example_video) & (hd["start_timestamp"] < 180)]
    report["example_timeline_video"] = example_video
    report["example_timeline_activities"] = acts_in_video[acts_in_video["start_time"] < 180][
        ["recipe_id", "high_level_activity_label", "start_time", "end_time"]
    ].to_dict("records")
    report["example_timeline_steps"] = [{"step_id": s["step_id"], "start": s["start"], "end": s["end"]} for s in steps_in_video]
    report["example_timeline_actions"] = narrs_in_video[["narration", "start_timestamp", "end_timestamp"]].to_dict("records")

    # --- section 6: segmentation rules on HD-EPIC and EPIC-100 ---
    hd_actions = [
        {"video": r.video_id, "start": r.start_timestamp, "end": r.end_timestamp, "narration": r.narration, "main_noun": (r.main_actions[0][1] if r.main_actions else (r.nouns[0] if r.nouns else None))}
        for r in hd.itertuples()
    ]
    ek_actions = [
        {"video": r.video_id, "start": r.start_timestamp, "end": r.stop_timestamp, "narration": r.narration, "main_noun": r.noun}
        for r in ek.itertuples()
    ]

    hd_r1 = rule_r1(hd_actions)
    hd_r2 = rule_r2(hd_r1)
    ek_r1 = rule_r1(ek_actions)
    ek_r2 = rule_r2(ek_r1)

    # "has a task attached": falls inside a labelled high-level activity span (recipe or background,
    # both carry a text label) OR inside a recipe step span.
    task_lookup: dict[str, list[tuple[float, float]]] = {}
    for _, row in recipe_ts.iterrows():
        task_lookup.setdefault(row["video_id"], []).append((row["start_time"], row["end_time"]))
    for s in steps:
        task_lookup.setdefault(s["video"], []).append((s["start"], s["end"]))

    report["hdepic_r1"] = summarize_segments(hd_r1, task_lookup)
    report["hdepic_r2"] = summarize_segments(hd_r2, task_lookup)
    report["ek100_r1"] = summarize_segments(ek_r1)
    report["ek100_r2"] = summarize_segments(ek_r2)
    report["hdepic_r2_merge_examples"] = [s for s in hd_r2 if s.get("merged")][:10]

    # --- section 7: proposed split by participant hours ---
    hours_by_participant: dict[str, float] = {}
    for vid, dur in video_durations.items():
        p = vid.split("-")[0]
        hours_by_participant[p] = hours_by_participant.get(p, 0.0) + dur / 3600
    report["hours_by_participant"] = {p: round(h, 3) for p, h in sorted(hours_by_participant.items())}

    r2_segments_per_video: dict[str, int] = Counter(s["video"] for s in hd_r2)
    r2_by_participant: dict[str, int] = Counter()
    for vid, n in r2_segments_per_video.items():
        r2_by_participant[vid.split("-")[0]] += n
    report["r2_segments_by_participant"] = dict(sorted(r2_by_participant.items()))

    print(json.dumps(report, indent=2, default=str))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
