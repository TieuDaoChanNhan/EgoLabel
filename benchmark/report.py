"""The EgoLabel-Bench summary: one row per labeler, the EgoLabel-Bench score and the four cells.

    python -m benchmark.report --runs benchmark/results/egolabel-bench \
        [--wgo-root data/wgo --fineart-root data/fineart100 [--ref ours-distill-v2]] [--out summary.md]

Reads <runs>/<testset>/<mode>/<labeler>/score.json, with <testset> wgo or fineart100 and <mode> task or
notask. Each cell is the headline label accuracy with its 95% interval: the subset average for WGO-Bench,
accuracy over all segments for FineART-100. A missing run is shown as "—".

The EgoLabel-Bench score is the unweighted mean of the four cells, so each test set and each task mode
counts equally; it is given only for a labeler with all four cells. With --wgo-root and --fineart-root its
95% interval comes from a joint bootstrap: each draw resamples WGO-Bench episodes (within subsets) and
FineART-100 tasks once, scores all four cells of every labeler on that same draw and averages them.
Because every labeler is scored on the same draws, --ref also gives the paired difference of the score
between that labeler and each other one. Rows are sorted by score, highest first.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from .common import read_jsonl
from .score import accuracies, clusters, resample

CELLS = [("wgo", "task"), ("wgo", "notask"), ("fineart100", "task"), ("fineart100", "notask")]
HEADLINE = {"wgo": ("subset_avg", "subset_avg_ci95"), "fineart100": ("pooled", "pooled_ci95")}
CLUSTER = {"wgo": "episode", "fineart100": "task"}
HEADERS = ["EgoLabel-Bench score", "WGO-Bench, task", "WGO-Bench, no task", "FineART-100, task", "FineART-100, no task"]


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def cell(score: dict | None, testset: str) -> str:
    if not score:
        return "—"
    acc, ci = HEADLINE[testset]
    lo, hi = score[ci]
    unjudged = f" ({score['unjudged']} unjudged)" if score.get("unjudged") else ""
    return f"{pct(score[acc])} [{pct(lo)}, {pct(hi)}]{unjudged}"


def collect(runs: Path) -> dict[str, dict[tuple[str, str], dict]]:
    out: dict[str, dict[tuple[str, str], dict]] = {}
    for testset, mode in CELLS:
        for f in sorted((runs / testset / mode).glob("*/score.json")):
            out.setdefault(f.parent.name, {})[(testset, mode)] = json.loads(f.read_text(encoding="utf-8"))
    return out


def point_score(cells: dict[tuple[str, str], dict]) -> float | None:
    """Mean of the four headline accuracies; None unless all four cells exist."""
    if any(c not in cells for c in CELLS):
        return None
    return sum(cells[c][HEADLINE[c[0]][0]] for c in CELLS) / len(CELLS)


def headline(testset: str, segments: list[dict[str, Any]], verdicts: dict[str, bool]) -> float:
    return accuracies(segments, verdicts)[HEADLINE[testset][0]]


def load_verdicts(runs: Path, names: list[str]) -> dict[str, dict[tuple[str, str], dict[str, bool]]]:
    out: dict[str, dict[tuple[str, str], dict[str, bool]]] = {}
    for name in names:
        out[name] = {}
        for testset, mode in CELLS:
            rows = read_jsonl(runs / testset / mode / name / "judged.jsonl")
            out[name][(testset, mode)] = {r["id"]: bool(r["match"]) for r in rows}
    return out


def ci95(xs: list[float]) -> list[float]:
    xs = sorted(xs)
    return [round(xs[int(0.025 * (len(xs) - 1))], 4), round(xs[int(0.975 * (len(xs) - 1))], 4)]


def score_bootstrap(segments: dict[str, list[dict[str, Any]]], verdicts: dict[str, dict[tuple[str, str], dict[str, bool]]],
                    draws: int = 2000, seed: int = 0, ref: str | None = None) -> dict[str, Any]:
    """Point score, 95% interval, and (with ref) the paired difference ref − labeler, on shared draws."""
    groups = {t: clusters(segments[t], CLUSTER[t]) for t in segments}
    rng = random.Random(seed)
    names = sorted(verdicts)
    samples: dict[str, list[float]] = {n: [] for n in names}
    for _ in range(draws):
        drawn = {t: resample(groups[t], rng) for t in sorted(groups)}
        for n in names:
            samples[n].append(sum(headline(t, drawn[t], verdicts[n][(t, m)]) for t, m in CELLS) / len(CELLS))
    out: dict[str, Any] = {"labelers": {}, "ref": ref, "paired": {}}
    for n in names:
        point = sum(headline(t, segments[t], verdicts[n][(t, m)]) for t, m in CELLS) / len(CELLS)
        out["labelers"][n] = {"score": round(point, 4), "ci95": ci95(samples[n])}
    if ref:
        for n in names:
            if n == ref:
                continue
            diffs = [a - b for a, b in zip(samples[ref], samples[n])]
            lo, hi = ci95(diffs)
            out["paired"][n] = {"diff": round(out["labelers"][ref]["score"] - out["labelers"][n]["score"], 4),
                                "ci95": [lo, hi], "clear": lo > 0 or hi < 0}
    return out


def table(scores: dict[str, dict[tuple[str, str], dict]], boot: dict[str, Any] | None = None) -> str:
    lines = ["| Labeler | " + " | ".join(HEADERS) + " |", "|---|" + "---|" * len(HEADERS)]

    def overall(name: str) -> tuple[float | None, str]:
        if boot and name in boot["labelers"]:
            b = boot["labelers"][name]
            return b["score"], f"{pct(b['score'])} [{pct(b['ci95'][0])}, {pct(b['ci95'][1])}]"
        p = point_score(scores[name])
        return p, ("—" if p is None else pct(p))

    rows = sorted(scores, key=lambda n: (-(overall(n)[0] if overall(n)[0] is not None else -1.0), n))
    for name in rows:
        cells = [overall(name)[1]] + [cell(scores[name].get(c), c[0]) for c in CELLS]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    if boot and boot.get("paired"):
        ref = boot["ref"]
        text += f"\nPaired difference of the EgoLabel-Bench score, {ref} minus each labeler:\n\n"
        text += "| Labeler | Difference [95% interval] | Clear |\n|---|---|---|\n"
        for name in sorted(boot["paired"], key=lambda n: -boot["paired"][n]["diff"]):
            p = boot["paired"][name]
            text += (f"| {name} | {100 * p['diff']:+.1f} [{100 * p['ci95'][0]:+.1f}, {100 * p['ci95'][1]:+.1f}] | "
                     f"{'yes' if p['clear'] else 'no'} |\n")
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--wgo-root", type=Path, default=None, help="for the interval of the EgoLabel-Bench score")
    ap.add_argument("--fineart-root", type=Path, default=None)
    ap.add_argument("--ref", default=None, help="labeler for the paired differences of the score")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="Markdown table")
    ap.add_argument("--json-out", type=Path, default=None, help="scores, intervals and paired differences")
    args = ap.parse_args()
    scores = collect(args.runs)
    boot = None
    if args.wgo_root and args.fineart_root:
        complete = [n for n in scores if point_score(scores[n]) is not None]
        if args.ref and args.ref not in complete:
            ap.error(f"--ref {args.ref} does not have all four cells")
        segments = {"wgo": read_jsonl(args.wgo_root / "segments.jsonl"),
                    "fineart100": read_jsonl(args.fineart_root / "segments.jsonl")}
        boot = score_bootstrap(segments, load_verdicts(args.runs, complete), args.draws, args.seed, args.ref)
    text = table(scores, boot)
    print(text, end="")
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    if args.json_out and boot:
        args.json_out.write_text(json.dumps(boot, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
