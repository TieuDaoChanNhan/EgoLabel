"""distill-v3 decisions on val: run scores, the threshold T, and "A beats B" (distill/PLAN.md, Section 2).

    python distill/v3/decide.py --root <eval_val> --judged-dir <dir> \
        --arms P1 P2 P3 --seeds 0 1 2 --compare P2:P1 P3:P1 \
        --out pilot_decisions.json

Reads <judged-dir>/judged_<arm>_s<seed>_<mode>.jsonl, mode `task` or `notask` (benchmark.judge output).
- Run score = mean over the two modes of the subset average (each source counts equally).
- T = 2 × pooled seed SD: the SD over seeds of each arm in --t-from, pooled (mean variance, ddof 1).
  Or pass --t to use a T measured earlier (from the pilot).
- A beats B: mean(A) − mean(B) > T and the paired bootstrap 95% interval of the difference excludes 0.
  One draw resamples val episodes within each source (2,000 draws); on that draw each arm's score is the
  mean over its seeds and both modes, so the interval covers the choice of segments, T the seed noise.
Also reports each arm's per-mode means (for rule 1's no-task check and rule 2's report).
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import read_jsonl  # noqa: E402
from benchmark.score import accuracies, clusters, resample  # noqa: E402

MODES = ("task", "notask")
Verdicts = dict[str, bool]


def load(judged_dir: Path, arms: list[str], seeds: list[int]) -> dict[str, dict[int, dict[str, Verdicts]]]:
    """arm -> seed -> mode -> {segment_id: match}. A missing file is an error: every run needs both modes."""
    out: dict[str, dict[int, dict[str, Verdicts]]] = {}
    for a in arms:
        for s in seeds:
            for m in MODES:
                p = judged_dir / f"judged_{a}_s{s}_{m}.jsonl"
                if not p.exists():
                    raise SystemExit(f"missing {p}")
                out.setdefault(a, {}).setdefault(s, {})[m] = {r["id"]: bool(r["match"]) for r in read_jsonl(p)}
    return out


def run_score(segments: list[dict[str, Any]], modes: dict[str, Verdicts]) -> float:
    return sum(accuracies(segments, modes[m])["subset_avg"] for m in MODES) / len(MODES)


def arm_score(segments: list[dict[str, Any]], runs: dict[int, dict[str, Verdicts]]) -> float:
    return statistics.fmean(run_score(segments, runs[s]) for s in sorted(runs))


def threshold(per_arm_run_scores: dict[str, list[float]]) -> float:
    """2 × sqrt(mean over arms of the seed variance, ddof 1)."""
    variances = [statistics.variance(v) for v in per_arm_run_scores.values() if len(v) > 1]
    if not variances:
        raise ValueError("T needs at least one arm with two or more seeds")
    return 2 * statistics.fmean(variances) ** 0.5


def paired_bootstrap(segments: list[dict[str, Any]], a: dict[int, dict[str, Verdicts]],
                     b: dict[int, dict[str, Verdicts]], draws: int, seed: int) -> list[float]:
    groups = clusters(segments, "episode")
    rng = random.Random(seed)
    diffs = []
    for _ in range(draws):
        drawn = resample(groups, rng)
        diffs.append(arm_score(drawn, a) - arm_score(drawn, b))
    diffs.sort()
    return [diffs[int(0.025 * (draws - 1))], diffs[int(0.975 * (draws - 1))]]


def beats(diff: float, ci: list[float], t: float) -> bool:
    return diff > t and ci[0] > 0


def decide(segments: list[dict[str, Any]], data: dict[str, dict[int, dict[str, Verdicts]]], compare: list[tuple[str, str]],
           t_from: list[str] | None, t_given: float | None, draws: int = 2000, seed: int = 0) -> dict[str, Any]:
    runs = {a: {s: round(run_score(segments, data[a][s]), 4) for s in sorted(data[a])} for a in data}
    arms = {a: {"score": round(statistics.fmean(runs[a].values()), 4),
                **{m: round(statistics.fmean(accuracies(segments, data[a][s][m])["subset_avg"] for s in data[a]), 4)
                   for m in MODES},
                "runs": runs[a]} for a in data}
    t = t_given if t_given is not None else threshold({a: list(runs[a].values()) for a in t_from or data})
    out: dict[str, Any] = {"T": round(t, 4), "T_from": "given" if t_given is not None else (t_from or sorted(data)),
                           "arms": arms, "comparisons": {}}
    for a, b in compare:
        diff = arms[a]["score"] - arms[b]["score"]
        ci = paired_bootstrap(segments, data[a], data[b], draws, seed)
        out["comparisons"][f"{a} vs {b}"] = {
            "diff": round(diff, 4), "ci95": [round(x, 4) for x in ci], "beats": beats(diff, ci, t),
            **{f"diff_{m}": round(arms[a][m] - arms[b][m], 4) for m in MODES}}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="val eval root (segments.jsonl with subset)")
    ap.add_argument("--judged-dir", type=Path, required=True)
    ap.add_argument("--arms", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--compare", nargs="*", default=[], help="A:B pairs, read as 'does A beat B'")
    ap.add_argument("--t-from", nargs="*", default=None, help="arms whose seed SD gives T (default: all)")
    ap.add_argument("--t", type=float, default=None, help="use this T instead of measuring it")
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    segments = read_jsonl(args.root / "segments.jsonl")
    pairs = [tuple(c.split(":")) for c in args.compare]
    res = decide(segments, load(args.judged_dir, args.arms, args.seeds), pairs, args.t_from, args.t, args.draws, args.seed)
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"DECIDE|T={res['T']}")
    for k, v in res["comparisons"].items():
        print(f"DECIDE|{k}: diff={v['diff']:+.4f} ci={v['ci95']} beats={v['beats']} "
              f"(task {v['diff_task']:+.4f}, notask {v['diff_notask']:+.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
