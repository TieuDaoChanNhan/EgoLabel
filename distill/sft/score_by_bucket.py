"""Accuracy broken down by `length_bucket` instead of by subset -- the same judge-verdict
aggregation `benchmark.score.accuracies()` does, just grouped on a different field. Reads the
eval root's segments.jsonl (built by build_eval_root.py) and a judged.jsonl.

    python score_by_bucket.py --root eval_root --judged judged_X.jsonl --out score_bucket_X.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import read_jsonl  # noqa: E402


def accuracies_by_bucket(segments: list[dict[str, Any]], verdicts: dict[str, bool]) -> dict[str, Any]:
    by_bucket: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for s in segments:
        cell = by_bucket[s["length_bucket"]]
        cell[0] += bool(verdicts.get(s["segment_id"], False))
        cell[1] += 1
    return {k: {"match": c[0], "n": c[1], "acc": c[0] / c[1] if c[1] else 0.0} for k, c in sorted(by_bucket.items())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--judged", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    segments = read_jsonl(args.root / "segments.jsonl")
    verdicts = {r["id"]: bool(r["match"]) for r in read_jsonl(args.judged)}
    result = accuracies_by_bucket(segments, verdicts)
    for bucket, v in result.items():
        print(f"{bucket:10s} {v['match']:4d}/{v['n']:<4d} {100 * v['acc']:5.1f}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
