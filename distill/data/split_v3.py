"""distill-v3 data split: the 40k training pool -> SFT (~34k) and GRPO (~6k), disjoint by episode.

    python distill/data/split_v3.py --pool final/train_pool.jsonl --out-dir data/v3

GRPO takes whole episodes, drawn with a fixed seed, per source until it holds at least
--grpo-per-source segments (so about 2,000 per source; one episode more or less). SFT keeps every
other row in the pool's own order, renumbered 0.. as `order` (the pool position is kept as
`pool_order`). GRPO rows are numbered 0.. in pool order too.

Every row gets `task_dropped` (bool): true for the fixed half of segments whose
sha256(segment_id + ":dropout-v3") falls in the lower half. Training replaces the task line of those
rows with `not given`; the same rows are dropped in every arm, seed and stage.

Writes sft.jsonl, grpo.jsonl and split_report.json (counts per source, dropped share, the episode
check). Never changes a label, task or boundary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import read_jsonl, write_jsonl  # noqa: E402

DROPOUT_SALT = ":dropout-v3"


def task_dropped(segment_id: str, salt: str = DROPOUT_SALT) -> bool:
    """Fixed per segment: true for the lower half of the sha256 range."""
    return hashlib.sha256((segment_id + salt).encode("utf-8")).digest()[0] < 128


def grpo_episodes(rows: list[dict[str, Any]], per_source: int, seed: int) -> set[tuple[str, str]]:
    """(source, episode_id) pairs for GRPO: whole episodes in a seeded random order, per source,
    until the source has at least per_source segments."""
    by_ep: dict[tuple[str, str], int] = Counter((r["source"], r["episode_id"]) for r in rows)
    chosen: set[tuple[str, str]] = set()
    rng = random.Random(seed)
    for source in sorted({r["source"] for r in rows}):
        eps = sorted(k for k in by_ep if k[0] == source)
        rng.shuffle(eps)
        n = 0
        for ep in eps:
            if n >= per_source:
                break
            chosen.add(ep)
            n += by_ep[ep]
    return chosen


def split(rows: list[dict[str, Any]], per_source: int, seed: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows = sorted(rows, key=lambda r: r["order"])
    grpo_eps = grpo_episodes(rows, per_source, seed)
    sft, grpo = [], []
    for r in rows:
        out = {**r, "pool_order": r["order"], "task_dropped": task_dropped(r["segment_id"])}
        (grpo if (r["source"], r["episode_id"]) in grpo_eps else sft).append(out)
    for i, r in enumerate(sft):
        r["order"] = i
    for i, r in enumerate(grpo):
        r["order"] = i
    return sft, grpo


def report(sft: list[dict[str, Any]], grpo: list[dict[str, Any]]) -> dict[str, Any]:
    eps_sft = {(r["source"], r["episode_id"]) for r in sft}
    eps_grpo = {(r["source"], r["episode_id"]) for r in grpo}
    ids_sft = {r["segment_id"] for r in sft}
    ids_grpo = {r["segment_id"] for r in grpo}

    def part(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {"rows": len(rows),
                "by_source": dict(sorted(Counter(r["source"] for r in rows).items())),
                "episodes": len({(r["source"], r["episode_id"]) for r in rows}),
                "task_dropped_share": round(sum(r["task_dropped"] for r in rows) / max(1, len(rows)), 4)}

    prefixes = {}
    for n in (4000, 8000, 12000, 16000, 24000, 34000):
        head = sft[:n]
        prefixes[str(n)] = {"rows": len(head), "by_source": dict(sorted(Counter(r["source"] for r in head).items())),
                            "task_dropped_share": round(sum(r["task_dropped"] for r in head) / max(1, len(head)), 4)}
    return {"sft": part(sft), "grpo": part(grpo), "sft_prefixes": prefixes,
            "episodes_in_both": len(eps_sft & eps_grpo), "segments_in_both": len(ids_sft & ids_grpo)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--grpo-per-source", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=3)
    args = ap.parse_args()
    sft, grpo = split(read_jsonl(args.pool), args.grpo_per_source, args.seed)
    rep = report(sft, grpo)
    if rep["episodes_in_both"] or rep["segments_in_both"]:
        print("SPLIT|error: an episode or segment is in both parts", flush=True)
        return 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / "sft.jsonl", sft)
    write_jsonl(args.out_dir / "grpo.jsonl", grpo)
    rep["settings"] = {"grpo_per_source": args.grpo_per_source, "seed": args.seed, "dropout_salt": DROPOUT_SALT}
    (args.out_dir / "split_report.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"SPLIT|sft={rep['sft']['rows']} grpo={rep['grpo']['rows']} "
          f"dropped sft={rep['sft']['task_dropped_share']} grpo={rep['grpo']['task_dropped_share']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
