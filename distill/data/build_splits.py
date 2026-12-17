"""Final filtering/sampling/ordering step of the data build: takes HD-EPIC's already-split
train/val/test jsonl (from hdepic_segments.py), RoboInter's unsplit candidates (from
robointer_segments.py) and, optionally, Galaxea's unsplit candidates (from galaxea_segments.py).
Applies the repeat cap and the episode-root train/val split to each robot source, and writes one
train file with the sources interleaved one row at a time by `order`, plus the per-source
val/test files. Never changes a segment boundary or label/task text -- only drops/reorders rows.

    python build_splits.py --hdepic-train train_hdepic.jsonl --hdepic-val val_hdepic.jsonl \
        --hdepic-test test_hdepic.jsonl --robointer-candidates robointer_candidates.jsonl \
        --galaxea-candidates galaxea_candidates.jsonl --exclude-json wgo_robointer_episodes.json \
        --seed 0 --n-train-robointer 13333 --n-val-robointer 300 \
        --n-train-galaxea 13333 --n-val-galaxea 300 --max-per-label 10 \
        --out-dir splits [--report report.json]

With only HD-EPIC and RoboInter the output is identical to the two-source build.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + ("\n" if rows else ""))


def normalize_label(label: str) -> str:
    return label.strip().lower()


def choose_val_roots(rows: list[dict[str, Any]], target_segments: int, seed: int,
                     per_root_cap: int | None = None) -> set[str]:
    """Shuffle roots (group_id), greedily add whole roots to val until target_segments is
    reached (never splits a root across val/train). With per_root_cap, a root counts for at most
    that many segments, so validation spreads over more roots."""
    by_root: dict[str, int] = {}
    for r in rows:
        by_root[r["group_id"]] = by_root.get(r["group_id"], 0) + 1
    if per_root_cap is not None:
        by_root = {k: min(v, per_root_cap) for k, v in by_root.items()}
    roots = list(by_root)
    random.Random(seed).shuffle(roots)
    val_roots: set[str] = set()
    total = 0
    for root in roots:
        if total >= target_segments:
            break
        val_roots.add(root)
        total += by_root[root]
    return val_roots


def apply_repeat_cap(rows: list[dict[str, Any]], max_per_label: int, seed: int) -> list[dict[str, Any]]:
    by_label: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_label.setdefault(normalize_label(r["label"]), []).append(r)
    rng = random.Random(seed)
    kept: list[dict[str, Any]] = []
    for label, group in by_label.items():
        if len(group) <= max_per_label:
            kept.extend(group)
        else:
            kept.extend(rng.sample(group, max_per_label))
    return kept


def subsample_to(rows: list[dict[str, Any]], n: int, seed: int) -> list[dict[str, Any]]:
    if len(rows) <= n:
        return rows
    return random.Random(seed).sample(rows, n)


def cap_per_root(rows: list[dict[str, Any]], cap: int, seed: int) -> list[dict[str, Any]]:
    by_root: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_root.setdefault(r["group_id"], []).append(r)
    rng = random.Random(seed)
    return [r for k in sorted(by_root) for r in (by_root[k] if len(by_root[k]) <= cap else rng.sample(by_root[k], cap))]


def split_robot_source(candidates: list[dict[str, Any]], n_train: int, n_val: int, max_per_label: int,
                       seed: int, val_per_root: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Root-level train/val split, repeat cap and subsampling for one robot source. With
    val_per_root, each validation root contributes at most that many segments (Galaxea, whose
    roots are whole tasks, so that validation covers several tasks)."""
    val_roots = choose_val_roots(candidates, n_val, seed, val_per_root)
    val_raw = [r for r in candidates if r["group_id"] in val_roots]
    if val_per_root is not None:
        val_raw = cap_per_root(val_raw, val_per_root, seed)
    train_raw = [r for r in candidates if r["group_id"] not in val_roots]

    val_capped = apply_repeat_cap(val_raw, max_per_label, seed)
    train_capped = apply_repeat_cap(train_raw, max_per_label, seed)

    val_final = subsample_to(val_capped, n_val, seed)
    train_final = subsample_to(train_capped, n_train, seed)

    for r in val_final:
        r["split"] = "val"
    for r in train_final:
        r["split"] = "train"

    info = {
        "n_val_roots": len(val_roots),
        "val_per_root": val_per_root,
        "n_val_raw": len(val_raw),
        "n_val_after_cap": len(val_capped),
        "n_val_final": len(val_final),
        "n_train_raw": len(train_raw),
        "n_train_after_cap": len(train_capped),
        "n_train_final": len(train_final),
        "val_target_met": len(val_final) >= n_val,
        "train_target_met": len(train_final) >= n_train,
    }
    return train_final, val_final, info


split_robointer = split_robot_source  # name used by the two-source build and its tests


def interleave_sources(sources: list[list[dict[str, Any]]], seed: int) -> list[dict[str, Any]]:
    """Shuffle each source (source i with seed + i) and take one row from each in turn, so every
    prefix of the result has the sources in (nearly) equal shares."""
    shuffled = []
    for i, rows in enumerate(sources):
        rows = list(rows)
        random.Random(seed + i).shuffle(rows)
        shuffled.append(rows)
    out: list[dict[str, Any]] = []
    order = 0
    for i in range(max((len(x) for x in shuffled), default=0)):
        for rows in shuffled:
            if i < len(rows):
                row = dict(rows[i])
                row["order"] = order
                out.append(row)
                order += 1
    return out


def interleave(hdepic_train: list[dict[str, Any]], robointer_train: list[dict[str, Any]],
               seed: int) -> list[dict[str, Any]]:
    return interleave_sources([hdepic_train, robointer_train], seed)


def prefix_checks(train: list[dict[str, Any]], checkpoints: list[int]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for n in checkpoints:
        prefix = train[:n]
        n_robot = sum(1 for r in prefix if r["source"] != "hdepic")
        by_source: dict[str, int] = {}
        for r in prefix:
            by_source[r["source"]] = by_source.get(r["source"], 0) + 1
        hdepic_rows = [r for r in prefix if r["source"] == "hdepic"]
        n_short_hdepic = sum(1 for r in hdepic_rows if r["duration"] < 1.0)
        participants = {r["group_id"] for r in hdepic_rows}
        labels = {normalize_label(r["label"]) for r in prefix}
        out[str(n)] = {
            "robot_frac": round(n_robot / len(prefix), 4) if prefix else None,
            "per_source": by_source,
            "hdepic_short_frac": round(n_short_hdepic / len(hdepic_rows), 4) if hdepic_rows else None,
            "n_hdepic_participants": len(participants),
            "n_distinct_labels": len(labels),
        }
    return out


def leak_checks(hdepic_train: list[dict[str, Any]], hdepic_val: list[dict[str, Any]], hdepic_test: list[dict[str, Any]],
                 robointer_train: list[dict[str, Any]], robointer_val: list[dict[str, Any]],
                 exclude_roots: set[str]) -> dict[str, Any]:
    p_train = {r["group_id"] for r in hdepic_train}
    p_val = {r["group_id"] for r in hdepic_val}
    p_test = {r["group_id"] for r in hdepic_test}
    root_train = {r["group_id"] for r in robointer_train}
    root_val = {r["group_id"] for r in robointer_val}
    return {
        "hdepic_participant_overlap_train_val": sorted(p_train & p_val),
        "hdepic_participant_overlap_train_test": sorted(p_train & p_test),
        "hdepic_participant_overlap_val_test": sorted(p_val & p_test),
        "robointer_root_overlap_train_val": sorted(root_train & root_val),
        "robointer_excluded_roots_present_train": sorted(root_train & exclude_roots),
        "robointer_excluded_roots_present_val": sorted(root_val & exclude_roots),
    }


def root_overlap_checks(name: str, train: list[dict[str, Any]], val: list[dict[str, Any]],
                        exclude_roots: set[str]) -> dict[str, Any]:
    root_train = {r["group_id"] for r in train}
    root_val = {r["group_id"] for r in val}
    return {
        f"{name}_root_overlap_train_val": sorted(root_train & root_val),
        f"{name}_excluded_roots_present_train": sorted(root_train & exclude_roots),
        f"{name}_excluded_roots_present_val": sorted(root_val & exclude_roots),
    }


def needed_episodes(rows: list[dict[str, Any]]) -> list[dict[str, int]]:
    """Unique (chunk, episode_index) pairs referenced by a set of RoboInter rows -- the input to
    download_robointer.py's videos phase."""
    seen: set[tuple[int, int]] = set()
    out: list[dict[str, int]] = []
    for r in rows:
        key = (r["src"]["chunk"], r["src"]["episode_index"])
        if key not in seen:
            seen.add(key)
            out.append({"chunk": key[0], "episode_index": key[1]})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hdepic-train", type=Path, required=True)
    ap.add_argument("--hdepic-val", type=Path, required=True)
    ap.add_argument("--hdepic-test", type=Path, required=True)
    ap.add_argument("--robointer-candidates", type=Path, required=True)
    ap.add_argument("--exclude-json", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-train-robointer", type=int, default=20000)
    ap.add_argument("--n-val-robointer", type=int, default=300)
    ap.add_argument("--galaxea-candidates", type=Path, default=None)
    ap.add_argument("--exclude-galaxea-json", type=Path, default=None,
                     help="JSON with an `exclude_episodes` list of Galaxea episode roots that appear in WGO-Bench")
    ap.add_argument("--n-train-galaxea", type=int, default=13333)
    ap.add_argument("--n-val-galaxea", type=int, default=300)
    ap.add_argument("--val-per-task-galaxea", type=int, default=25,
                    help="at most this many validation segments per Galaxea task, so validation covers 12+ tasks")
    ap.add_argument("--max-per-label", type=int, default=10)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    hdepic_train = read_jsonl(args.hdepic_train)
    hdepic_val = read_jsonl(args.hdepic_val)
    hdepic_test = read_jsonl(args.hdepic_test)
    candidates = read_jsonl(args.robointer_candidates)
    exclude_roots = set(json.loads(args.exclude_json.read_text())["exclude_droid_episodes"])

    robointer_train, robointer_val, split_info = split_robointer(
        candidates, args.n_train_robointer, args.n_val_robointer, args.max_per_label, args.seed)

    sources = [hdepic_train, robointer_train]
    galaxea_train, galaxea_val, galaxea_info, galaxea_leaks = [], [], None, {}
    if args.galaxea_candidates is not None:
        galaxea_exclude = (set(json.loads(args.exclude_galaxea_json.read_text())["exclude_episodes"])
                           if args.exclude_galaxea_json else set())
        galaxea_candidates = [r for r in read_jsonl(args.galaxea_candidates) if r["group_id"] not in galaxea_exclude]
        galaxea_train, galaxea_val, galaxea_info = split_robot_source(
            galaxea_candidates, args.n_train_galaxea, args.n_val_galaxea, args.max_per_label, args.seed,
            val_per_root=args.val_per_task_galaxea)
        galaxea_leaks = root_overlap_checks("galaxea", galaxea_train, galaxea_val, galaxea_exclude)
        sources.append(galaxea_train)

    train = interleave_sources(sources, args.seed)

    write_jsonl(args.out_dir / "train.jsonl", train)
    write_jsonl(args.out_dir / "val_hdepic.jsonl", hdepic_val)
    write_jsonl(args.out_dir / "val_robointer.jsonl", robointer_val)
    write_jsonl(args.out_dir / "test_hdepic.jsonl", hdepic_test)
    write_jsonl(args.out_dir / "robointer_needed_episodes.jsonl", needed_episodes(robointer_train + robointer_val))
    if galaxea_val:
        write_jsonl(args.out_dir / "val_galaxea.jsonl", galaxea_val)

    checkpoints = [n for n in [1000, 2000, 4000, 8000, 12000, 16000, 32000, 40000] if n <= len(train)]
    report = {
        "robointer_split_info": split_info,
        "galaxea_split_info": galaxea_info,
        "n_val_galaxea": len(galaxea_val),
        "n_train": len(train),
        "n_val_hdepic": len(hdepic_val),
        "n_val_robointer": len(robointer_val),
        "n_test_hdepic": len(hdepic_test),
        "prefix_checks": prefix_checks(train, checkpoints),
        "leak_checks": {**leak_checks(hdepic_train, hdepic_val, hdepic_test, robointer_train, robointer_val, exclude_roots),
                        **galaxea_leaks},
    }
    if args.report:
        args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
