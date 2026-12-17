"""Statistics on the DROID subset of InternRobotics/RoboInter-Data, to decide how to sample robot
segments for training.

    python robointer_stats.py \
        --episodes-jsonl .../meta/episodes.jsonl \
        --tasks-jsonl .../meta/tasks.jsonl \
        --range-nop .../range_nop_droid_all.json \
        --exclude-json .../benchmark/results/wgo_robointer_episodes.json \
        --chunk-dir .../data/chunk-000 \
        --out report_data.json

Only reads RoboInter-Data's own DROID-subset annotation/metadata (LeRobot v2.1 `meta/*.jsonl` files,
`range_nop_droid_all.json`, and a sample of `data/chunk-000/*.parquet` episode files) plus the
`exclude_droid_episodes` list already committed in `benchmark/results/wgo_robointer_episodes.json`
(no other WGO-Bench file or statistic is read). RH20T is out of scope.

The per-episode duration/substask/quality statistics come from one data chunk (`chunk-000`, 1000 of
152,986 episodes, ~0.65%), not the full dataset -- downloading the other 152 chunks (another ~34 GB)
was out of scope for a CPU-only survey. This is noted wherever a chunk-000-only number is reported.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

BUCKETS = [("<1s", 0.0, 1.0), ("1-2s", 1.0, 2.0), ("2-5s", 2.0, 5.0), ("5-15s", 5.0, 15.0), (">15s", 15.0, float("inf"))]
FPS = 10.0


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


def load_episodes_meta(path: Path) -> pd.DataFrame:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return pd.DataFrame(rows)


def load_range_nop(path: Path) -> dict[str, list[int]]:
    return json.loads(path.read_text())


def episode_roots_and_views(range_nop: dict[str, list[int]]) -> tuple[set[str], dict[str, set[str]]]:
    roots: set[str] = set()
    views_by_root: dict[str, set[str]] = {}
    for key in range_nop:
        root, _, view = key.partition("_")
        roots.add(root)
        views_by_root.setdefault(root, set()).add(view)
    return roots, views_by_root


def parse_time_clip(s: str) -> list[tuple[int, int]]:
    """"[[0, 168], [169, 267], ...]" -> [(0, 168), (169, 267), ...]. Frame indices, 0-based, inclusive
    on both ends (confirmed: consecutive segments' end+1 == next start, and the last segment's end
    equals the episode's last frame_index)."""
    return [tuple(seg) for seg in json.loads(s)]


def load_chunk_substasks(chunk_dir: Path, seed: int = 0) -> pd.DataFrame:
    """One row per (episode, time_clip segment): episode_name, instruction, substask text,
    primitive_skill, quality, start/end frame, duration_s. Reads only the columns needed."""
    files = sorted(chunk_dir.glob("episode_*.parquet"))
    cols = [
        "frame_index",
        "episode_name",
        "camera_view",
        "episode_index",
        "annotation.time_clip",
        "annotation.substask",
        "annotation.instruction_add",
        "annotation.primitive_skill",
        "Q_annotation.substask",
    ]
    rows: list[dict[str, Any]] = []
    episode_rows: list[dict[str, Any]] = []
    n_bad_time_clip = 0
    for f in files:
        df = pd.read_parquet(f, columns=cols)
        episode_name = df["episode_name"].iloc[0]
        instruction = df["annotation.instruction_add"].iloc[0]
        episode_index = int(df["episode_index"].iloc[0])
        n_frames = int(df["frame_index"].max()) + 1
        raw_time_clip = df["annotation.time_clip"].iloc[0]
        try:
            segments = parse_time_clip(raw_time_clip)
        except (json.JSONDecodeError, TypeError):
            n_bad_time_clip += 1
            continue
        episode_rows.append(
            {"episode_name": episode_name, "episode_index": episode_index, "instruction": instruction, "n_frames": n_frames, "n_substasks": len(segments)}
        )
        by_frame = df.set_index("frame_index")
        for seg_i, (start, end) in enumerate(segments):
            start_c = max(0, min(start, n_frames - 1))
            r = by_frame.loc[start_c]
            rows.append(
                {
                    "episode_name": episode_name,
                    "episode_index": episode_index,
                    "seg_index": seg_i,
                    "instruction": instruction,
                    "substask": r["annotation.substask"],
                    "primitive_skill": r["annotation.primitive_skill"],
                    "quality": r["Q_annotation.substask"],
                    "start_frame": int(start),
                    "end_frame": int(end),
                    "n_episode_frames": n_frames,
                }
            )
    sub = pd.DataFrame(rows)
    sub["duration_s"] = (sub["end_frame"] - sub["start_frame"] + 1) / FPS
    return sub, pd.DataFrame(episode_rows), n_bad_time_clip


def consecutive_stats(sub: pd.DataFrame) -> dict[str, Any]:
    gap_buckets: Counter[str] = Counter()
    n_overlap = 0
    n_touch = 0
    n_pairs = 0
    covered_total = 0.0
    frames_total = 0
    for ep, g in sub.groupby("episode_name"):
        g = g.sort_values("start_frame")
        starts = g["start_frame"].to_numpy()
        ends = g["end_frame"].to_numpy()
        covered_total += (ends - starts + 1).sum()
        frames_total += int(g["n_episode_frames"].iloc[0])
        for i in range(len(starts) - 1):
            n_pairs += 1
            gap = starts[i + 1] - ends[i] - 1  # frames strictly between
            if gap < 0:
                n_overlap += 1
            elif gap == 0:
                n_touch += 1
            elif gap <= 10:  # <=1s at 10fps
                gap_buckets["<=1s"] += 1
            elif gap <= 50:  # <=5s
                gap_buckets["1-5s"] += 1
            else:
                gap_buckets[">5s"] += 1
    return {
        "n_consecutive_pairs": n_pairs,
        "n_overlap": n_overlap,
        "n_touching": n_touch,
        "overlap_rate": round(n_overlap / n_pairs, 4) if n_pairs else None,
        "touching_rate": round(n_touch / n_pairs, 4) if n_pairs else None,
        "gap_buckets": dict(gap_buckets),
        "gap_rate": {k: round(v / n_pairs, 4) for k, v in gap_buckets.items()} if n_pairs else {},
        "coverage_fraction": round(covered_total / frames_total, 4) if frames_total else None,
    }


def label_style_stats(texts: list[str], seed: int = 0) -> dict[str, Any]:
    word_counts = np.array([len(t.split()) for t in texts])
    rng = random.Random(seed)
    sample = rng.sample(texts, min(30, len(texts)))
    return {
        "n": len(texts),
        "word_count_median": float(np.median(word_counts)),
        "word_count_p90": float(np.percentile(word_counts, 90)),
        "sample_30_seed0": sample,
    }


def top_n_words(texts: list[str], n: int, position: str = "first") -> list[tuple[str, int]]:
    """Crude verb/noun proxy: first word (position="first") as a verb proxy, or all words minus the
    first few common ones as a noun proxy. Used only for a top-20 list, not for the starts-with-verb
    rate (computed separately against the actual first word)."""
    words = []
    for t in texts:
        toks = re.findall(r"[a-zA-Z']+", t.lower())
        if not toks:
            continue
        if position == "first":
            words.append(toks[0])
        else:
            words.extend(toks[1:])
    return Counter(words).most_common(n)


_STOPWORDS = {
    "the", "a", "an", "to", "on", "in", "of", "and", "it", "with", "from", "into", "onto", "at",
    "its", "this", "that", "for", "then", "up", "down", "back", "over", "under", "my", "right",
    "left", "hand", "is", "are", "be", "so", "as", "away", "out", "off", "them", "it's",
}


def top_nouns(texts: list[str], n: int = 20) -> list[tuple[str, int]]:
    words = []
    for t in texts:
        toks = re.findall(r"[a-zA-Z']+", t.lower())
        words.extend(w for w in toks[1:] if w not in _STOPWORDS and len(w) > 2)
    return Counter(words).most_common(n)


def starts_with_verb_rate(texts: list[str], verb_vocab: set[str]) -> float:
    n_ok = 0
    for t in texts:
        toks = re.findall(r"[a-zA-Z']+", t.lower())
        if toks and toks[0] in verb_vocab:
            n_ok += 1
    return round(n_ok / len(texts), 4) if texts else 0.0


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes-jsonl", type=Path, required=True)
    ap.add_argument("--tasks-jsonl", type=Path, required=True)
    ap.add_argument("--range-nop", type=Path, required=True)
    ap.add_argument("--exclude-json", type=Path, required=True)
    ap.add_argument("--chunk-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    report: dict[str, Any] = {}

    episodes_meta = load_episodes_meta(args.episodes_jsonl)
    tasks_meta = load_episodes_meta(args.tasks_jsonl)
    range_nop = load_range_nop(args.range_nop)
    exclude = json.loads(args.exclude_json.read_text())["exclude_droid_episodes"]

    roots, views_by_root = episode_roots_and_views(range_nop)
    report["total_episode_names_range_nop"] = len(range_nop)
    report["total_episode_roots"] = len(roots)
    report["views_per_root_distribution"] = dict(Counter(len(v) for v in views_by_root.values()))
    report["total_episodes_lerobot_info"] = None  # filled by caller from info.json if desired
    report["total_tasks"] = len(tasks_meta)
    report["total_episodes_meta_jsonl"] = len(episodes_meta)

    found = [e for e in exclude if e in roots]
    missing = [e for e in exclude if e not in roots]
    report["exclude_check"] = {"n_exclude": len(exclude), "n_found": len(found), "missing": missing}

    remaining_roots = roots - set(exclude)
    report["n_roots_after_exclusion"] = len(remaining_roots)
    report["n_episode_names_after_exclusion"] = sum(len(views_by_root[r]) for r in remaining_roots)

    sub, ep, n_bad_time_clip = load_chunk_substasks(args.chunk_dir, seed=args.seed)
    report["chunk_sample_note"] = "all stats below in this section are from data/chunk-000 only (1000 of 152,986 episodes)"
    report["chunk_n_bad_time_clip"] = n_bad_time_clip
    report["chunk_n_episodes"] = int(ep.shape[0])
    report["chunk_n_distinct_roots"] = int(ep["episode_name"].str.split("_", n=1).str[0].nunique())
    report["substasks_per_episode"] = duration_stats(ep["n_substasks"])
    report["substask_duration_stats"] = duration_stats(sub["duration_s"])
    report["consecutive_substasks"] = consecutive_stats(sub)

    quality_counts = sub["quality"].value_counts().to_dict()
    report["substask_quality_counts"] = quality_counts
    report["primitive_skill_counts"] = sub["primitive_skill"].value_counts().head(30).to_dict()
    report["n_empty_substask"] = int((sub["substask"].str.strip() == "").sum())
    report["n_empty_instruction"] = int((sub["instruction"].str.strip() == "").sum())
    dup_substasks = sub["substask"].value_counts()
    report["top20_duplicate_substasks"] = dup_substasks.head(20).to_dict()
    report["n_distinct_substasks"] = int(sub["substask"].nunique())

    report["substask_label_style"] = label_style_stats(sub["substask"].tolist(), seed=args.seed)
    report["instruction_label_style"] = label_style_stats(ep["instruction"].tolist(), seed=args.seed)
    report["top20_first_word_substask"] = top_n_words(sub["substask"].tolist(), 20, "first")
    report["top20_nouns_substask"] = top_nouns(sub["substask"].tolist(), 20)

    verb_vocab = {w for w, _ in top_n_words(sub["substask"].tolist(), 60, "first")}
    report["substask_starts_with_verb_rate"] = starts_with_verb_rate(sub["substask"].tolist(), verb_vocab)

    # 30 random substasks with episode duration + instruction (seed 0)
    rng = random.Random(args.seed)
    idx = rng.sample(range(len(sub)), min(30, len(sub)))
    report["sample_30_substasks_with_context"] = sub.iloc[idx][["substask", "duration_s", "instruction"]].to_dict("records")

    print(json.dumps(report, indent=2, default=str))
    if args.out:
        args.out.write_text(json.dumps(report, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
