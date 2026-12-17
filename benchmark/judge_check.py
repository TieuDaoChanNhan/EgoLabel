"""Check the judge against people: draw label pairs into a blind rating sheet, then compare.

    python -m benchmark.judge_check draw --out-dir judge_check \
        --set fineart100 ../data/fineart100 runs/fineart100/task/teacher/judged.jsonl 60 task \
        --set wgo ../data/wgo results/zeroshot-v1/zs-qwen36-27b/judged.jsonl 60 subset

    python -m benchmark.judge_check score --out-dir judge_check --sheet judge_check/sheet_rater1.csv \
        [--sheet judge_check/sheet_rater2.csv]

draw: from each test set, N pairs (human label, predicted label) that the judge has graded, half of them
accepted and half rejected, spread evenly over the strata (`task` or `subset`). Pairs whose prediction is
empty are skipped. All pairs are shuffled into one sheet. The sheet shows only the task and the two labels:
not the judge's verdict and not the test set. Writes
    pairs.jsonl        row, set, id, task, gold_label, pred_label, judge_match   (the key; not for raters)
    sheet.csv          row, task, gold_label, pred_label, match                  (copy once per rater)

A rater fills `match` with y or n using the rubric in judge.py, reading only the text.

score: per test set, agreement and Cohen's kappa between each rater and the judge, and between two
raters when two sheets are given. Every row must be rated.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import read_jsonl, write_jsonl
from .judge_agreement import agreement

SHEET_FIELDS = ["row", "task", "gold_label", "pred_label", "match"]
YES, NO = {"y", "yes", "1", "true", "match"}, {"n", "no", "0", "false", "no match"}


def spread(items: list[dict[str, Any]], key: str, n: int, rng: random.Random) -> list[dict[str, Any]]:
    """n items taken round-robin over the groups of `key` (groups and items in random order)."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        groups[it[key]].append(it)
    order = sorted(groups)
    rng.shuffle(order)
    for g in order:
        rng.shuffle(groups[g])
    out: list[dict[str, Any]] = []
    while len(out) < n and any(groups[g] for g in order):
        for g in order:
            if groups[g] and len(out) < n:
                out.append(groups[g].pop())
    if len(out) < n:
        raise ValueError(f"only {len(out)} items, {n} requested")
    return out


def draw_set(name: str, segments: list[dict[str, Any]], judged: list[dict[str, Any]], n: int, strata: str,
             rng: random.Random) -> list[dict[str, Any]]:
    """n judged pairs of one test set: n//2 accepted, the rest rejected, spread over `strata`."""
    seg = {s["segment_id"]: s for s in segments}
    pairs = [{"set": name, "id": j["id"], "task": seg[j["id"]].get("task", ""), "stratum": seg[j["id"]][strata],
              "gold_label": j["gold_label"], "pred_label": j["pred_label"], "judge_match": bool(j["match"])}
             for j in judged if j["id"] in seg and (j.get("pred_label") or "").strip()]
    accepted = spread([p for p in pairs if p["judge_match"]], "stratum", n // 2, rng)
    rejected = spread([p for p in pairs if not p["judge_match"]], "stratum", n - n // 2, rng)
    return accepted + rejected


def read_sheet(path: Path) -> dict[int, bool]:
    with path.open(newline="", encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))
    out = {}
    for r in rows:
        v = (r.get("match") or "").strip().lower()
        if v not in YES | NO:
            raise ValueError(f"{path.name}: row {r.get('row')} is not rated y or n: {v!r}")
        out[int(r["row"])] = v in YES
    return out


def report(pairs: list[dict[str, Any]], sheets: dict[str, dict[int, bool]]) -> dict[str, Any]:
    missing = {name: sorted({p["row"] for p in pairs} - set(s)) for name, s in sheets.items()}
    if any(missing.values()):
        raise ValueError(f"unrated rows: {missing}")
    out: dict[str, Any] = {}
    for test_set in sorted({p["set"] for p in pairs}) + ["all"]:
        ps = [p for p in pairs if test_set in ("all", p["set"])]
        judge = [p["judge_match"] for p in ps]
        res: dict[str, Any] = {name: agreement([s[p["row"]] for p in ps], judge) for name, s in sheets.items()}
        names = list(sheets)
        if len(names) == 2:
            a, b = sheets[names[0]], sheets[names[1]]
            res["rater_vs_rater"] = agreement([a[p["row"]] for p in ps], [b[p["row"]] for p in ps])
        out[test_set] = res
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("draw")
    d.add_argument("--out-dir", type=Path, required=True)
    d.add_argument("--set", nargs=5, action="append", required=True,
                   metavar=("NAME", "ROOT", "JUDGED", "N", "STRATA"), help="STRATA: task or subset")
    d.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("score")
    s.add_argument("--out-dir", type=Path, required=True)
    s.add_argument("--sheet", type=Path, action="append", required=True, help="one per rater, at most two")
    args = ap.parse_args()

    if args.cmd == "draw":
        rng = random.Random(args.seed)
        pairs: list[dict[str, Any]] = []
        for name, root, judged, n, strata in args.set:
            pairs += draw_set(name, read_jsonl(Path(root) / "segments.jsonl"), read_jsonl(Path(judged)), int(n), strata, rng)
        rng.shuffle(pairs)
        for i, p in enumerate(pairs, 1):
            p["row"] = i
            p.pop("stratum")
        args.out_dir.mkdir(parents=True, exist_ok=True)
        write_jsonl(args.out_dir / "pairs.jsonl", pairs)
        with (args.out_dir / "sheet.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=SHEET_FIELDS)
            w.writeheader()
            for p in pairs:
                w.writerow({"row": p["row"], "task": p["task"], "gold_label": p["gold_label"],
                            "pred_label": p["pred_label"], "match": ""})
        print(f"CHECK|{len(pairs)} pairs -> {args.out_dir}/sheet.csv", flush=True)
        return 0

    if len(args.sheet) > 2:
        raise SystemExit("at most two sheets")
    pairs = read_jsonl(args.out_dir / "pairs.jsonl")
    result = report(pairs, {p.stem: read_sheet(p) for p in args.sheet})
    (args.out_dir / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for test_set, res in result.items():
        for who, a in res.items():
            print(f"{test_set:12s} {who:16s} n={a['n']:3d} agreement={a['agreement']:.3f} kappa={a['kappa']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
