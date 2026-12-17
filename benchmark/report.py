"""The EgoLabel-Eval summary: one row per labeler, four cells (two test sets × task given / no task).

    python -m benchmark.report --runs benchmark/results/egolabel-eval [--out summary.md]

Reads <runs>/<testset>/<mode>/<labeler>/score.json, with <testset> wgo or fineart100 and <mode> task or
notask. Each cell is the headline label accuracy with its 95% interval: the subset average for WGO-Bench,
accuracy over all segments for FineART-100. A missing run is shown as "—". Rows are sorted by labeler name.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CELLS = [("wgo", "task"), ("wgo", "notask"), ("fineart100", "task"), ("fineart100", "notask")]
HEADLINE = {"wgo": ("subset_avg", "subset_avg_ci95"), "fineart100": ("pooled", "pooled_ci95")}
HEADERS = ["WGO-Bench, task", "WGO-Bench, no task", "FineART-100, task", "FineART-100, no task"]


def cell(score: dict | None, testset: str) -> str:
    if not score:
        return "—"
    acc, ci = HEADLINE[testset]
    lo, hi = score[ci]
    unjudged = f" ({score['unjudged']} unjudged)" if score.get("unjudged") else ""
    return f"{100 * score[acc]:.1f} [{100 * lo:.1f}, {100 * hi:.1f}]{unjudged}"


def collect(runs: Path) -> dict[str, dict[tuple[str, str], dict]]:
    out: dict[str, dict[tuple[str, str], dict]] = {}
    for testset, mode in CELLS:
        for f in sorted((runs / testset / mode).glob("*/score.json")):
            out.setdefault(f.parent.name, {})[(testset, mode)] = json.loads(f.read_text(encoding="utf-8"))
    return out


def table(scores: dict[str, dict[tuple[str, str], dict]]) -> str:
    lines = ["| Labeler | " + " | ".join(HEADERS) + " |", "|---|" + "---|" * len(CELLS)]
    for name in sorted(scores):
        lines.append(f"| {name} | " + " | ".join(cell(scores[name].get(c), c[0]) for c in CELLS) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    text = table(collect(args.runs))
    print(text, end="")
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
