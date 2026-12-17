"""Check, before any RL training, that the reward judge agrees with the evaluation judge.

The 32B judge's verdicts on the validation predictions (already in `judged_*.jsonl`) are the
reference; the reward judge re-judges the same (reference label, predicted label, task) triples
with the same rubric. The reward judge passes if, on the sampled pairs, false accepts (it says
*match* where the 32B judge says *no match*) are at most `--max-false-accept` and Cohen's kappa
is at least `--min-kappa`; both thresholds are fixed before the run.

    python distill/rl/check_judge.py --root <eval_val> --judged <val>/judged_*.jsonl \
        --base-url http://127.0.0.1:8010/v1 --model Qwen/Qwen3.5-4B --sample 4000 --out check_judge.json

Exit code 0 if the judge passes, 2 if it does not.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import chat, parse_match, read_jsonl  # noqa: E402
from benchmark.judge import judge_prompt  # noqa: E402


def kappa(a: list[bool], b: list[bool]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="eval root with segments.jsonl (for the task)")
    ap.add_argument("--judged", type=Path, nargs="+", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--sample", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--max-false-accept", type=float, default=0.10)
    ap.add_argument("--min-kappa", type=float, default=0.70)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    task = {s["segment_id"]: s.get("task", "") for s in read_jsonl(args.root / "segments.jsonl")}
    pairs = {}
    for f in args.judged:
        for r in read_jsonl(f):
            if r.get("skipped") or not r.get("pred_label"):
                continue  # failed predictions are never sent to a judge
            key = (r["gold_label"], r["pred_label"], task.get(r["id"], ""))
            pairs.setdefault(key, bool(r["match"]))
    keys = sorted(pairs)
    random.Random(args.seed).shuffle(keys)
    keys = keys[: args.sample]

    def one(k):
        reply = chat(args.base_url, args.model, [{"role": "user", "content": judge_prompt(*k)}],
                     max_tokens=64, timeout=120, retries=3, disable_thinking=True)
        return parse_match(reply["text"])

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        small = list(ex.map(one, keys))
    big = [pairs[k] for k in keys]
    n_no, n_yes = sum(not b for b in big), sum(big)
    fa = sum(s and not b for s, b in zip(small, big)) / max(1, n_no)
    fr = sum(b and not s for s, b in zip(small, big)) / max(1, n_yes)
    rep = {"model": args.model, "pairs": len(keys), "reference_match": n_yes, "reference_no_match": n_no,
           "agreement": round(sum(s == b for s, b in zip(small, big)) / len(keys), 4),
           "kappa": round(kappa(small, big), 4), "false_accept": round(fa, 4), "false_reject": round(fr, 4),
           "thresholds": {"max_false_accept": args.max_false_accept, "min_kappa": args.min_kappa}}
    rep["pass"] = rep["false_accept"] <= args.max_false_accept and rep["kappa"] >= args.min_kappa
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print("CHECK_JUDGE|" + json.dumps(rep), flush=True)
    return 0 if rep["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
