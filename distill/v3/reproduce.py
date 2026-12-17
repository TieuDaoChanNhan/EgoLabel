"""Recompute every distill-v3 number of distill/README.md and distill/REPORT.md from the published outputs.

    # the 352 verdict files are committed here; or take them from Hugging Face:
    mkdir v3-verdicts && tar -xzf distill/v3/results/verdicts.tar.gz -C v3-verdicts
    #   hf download TieuDaoChanNhan/egolabel-v3 --repo-type dataset --include "*judged*" --local-dir v3-verdicts
    python distill/v3/reproduce.py --hf v3-verdicts --out /tmp/v3-results
    diff -r /tmp/v3-results distill/v3/results   # only the input and archive files differ

Needs only the judge verdicts (no GPU, no video; about 2 minutes on one CPU) and two files committed here:
`results/val_segments.jsonl` (the 1,600 val segments: id, source, episode) and `results/test_clusters.json`
(EgoLabel-Bench: WGO-Bench segment -> subset and episode, FineART-100 segment -> task, in file order).

Writes, in --out:
  val_scores.json   every val run: score, with task, no task (subset average, ×100)
  pilot.json        Stage 0 rules (distill/v3/decide.py, T measured on the three arms)
  s1_curve.json     Stage 1 seed-0 curve and the chosen sizes (T = pilot T)
  s1_seeds.json     Stage 1, three seeds at the chosen sizes (T from those two arms)
  s2_best.json      highest-val checkpoint of each Stage 2 run
  s2.json           Stage 2 comparisons (T = 0: "beats" = interval above 0)
  test.json         EgoLabel-Bench: each checkpoint, group means, paired comparisons
  test_refs.json    final models against the teacher and other labelers
Each file matches the one the decisions were made with; the script prints every table.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark.common import read_jsonl  # noqa: E402
from decide import MODES, decide, run_score  # noqa: E402
from benchmark.score import accuracies  # noqa: E402

HERE = Path(__file__).resolve().parent
PILOT_T = 0.0197
CELLS = [("wgo", "task"), ("wgo", "notask"), ("fineart100", "task"), ("fineart100", "notask")]
TEST_GROUPS = {
    "SFT human": ["v3-s1-H24k-s0", "v3-s1-H24k-s1", "v3-s1-H24k-s2"],
    "SFT cleaned": ["v3-s1-C34k-s0", "v3-s1-C34k-s1", "v3-s1-C34k-s2"],
    "GRPO DS human": ["v3-s2-Hds-s0", "v3-s2-Hds-s1"], "GRPO DS cleaned": ["v3-s2-Cds-s0", "v3-s2-Cds-s1"],
    "GRPO noDS human": ["v3-s2-Hnods-s0", "v3-s2-Hnods-s1"], "GRPO noDS cleaned": ["v3-s2-Cnods-s0", "v3-s2-Cnods-s1"],
    "control human": ["v3-s2-Hctl-s0", "v3-s2-Hctl-s1"], "control cleaned": ["v3-s2-Cctl-s0", "v3-s2-Cctl-s1"]}
TEST_PAIRS = [("SFT cleaned", "SFT human"), ("GRPO DS cleaned", "GRPO DS human"),
              ("GRPO noDS cleaned", "GRPO noDS human"), ("control cleaned", "control human"),
              ("GRPO DS human", "control human"), ("GRPO DS cleaned", "control cleaned"),
              ("GRPO DS human", "GRPO noDS human"), ("GRPO DS cleaned", "GRPO noDS cleaned"),
              ("GRPO DS human", "SFT human"), ("GRPO DS cleaned", "SFT cleaned")]
REFS = {"Neon (teacher)": ["neon-medium"], "Qwen3.6-27B": ["qwen36-27b"], "distill-v2": ["ours-distill-v2"],
        "Qwen3.5-4B": ["qwen35-4b"], "Qwen3-VL-8B": ["qwen3vl8b"], "Qwen3-VL-4B base": ["qwen3vl4b"],
        "FLORA": ["flora"], "InternVL3.5-4B": ["internvl35-4b"], "Gemma-4-E4B": ["gemma4-e4b"]}


def verdicts(path: Path) -> dict[str, bool]:
    if not path.exists():
        raise SystemExit(f"missing {path}: download the verdicts first (see the docstring)")
    return {r["id"]: bool(r["match"]) for r in read_jsonl(path)}


# ---------------------------------------------------------------- val
def load_runs(d: Path, names: dict[str, tuple[str, int]]) -> dict[str, dict[int, dict[str, dict[str, bool]]]]:
    """names: file stem (e.g. 'Hds400_s0') -> (arm, seed)."""
    out: dict = {}
    for stem, (arm, seed) in names.items():
        out.setdefault(arm, {})[seed] = {m: verdicts(d / f"judged_{stem}_{m}.jsonl") for m in MODES}
    return out


def val_part(hf: Path, out: Path, seg: list) -> None:
    dirs = {"pilot": hf / "stage0-pilot/val", "s1": hf / "stage1-sft/val", "s2": hf / "stage2-grpo/val",
            "zero-shot": hf / "val-zeroshot"}
    scores = {}
    for part, d in dirs.items():
        for p in sorted(d.glob("judged_*_task.jsonl")):
            stem = p.name[len("judged_"):-len("_task.jsonl")]
            v = {m: verdicts(d / f"judged_{stem}_{m}.jsonl") for m in MODES}
            acc = {m: 100 * accuracies(seg, v[m])["subset_avg"] for m in MODES}
            scores[f"{part}/{stem}"] = [round(100 * run_score(seg, v), 2), round(acc["task"], 2), round(acc["notask"], 2)]
    dump(out / "val_scores.json", scores)

    pv = hf / "stage0-pilot/val"
    pilot = decide(seg, load_runs(pv, {f"{a}_s{s}": (a, s) for a in ("P1", "P2", "P3") for s in (0, 1, 2)}),
                   [("P2", "P1"), ("P3", "P1")], None, None)
    dump(out / "pilot.json", pilot)

    sv = hf / "stage1-sft/val"
    arms = [f"{h}{k}k" for h in "HC" for k in (4, 8, 12, 16, 24, 34)]
    curve = decide(seg, load_runs(sv, {f"{a}_s0": (a, 0) for a in arms}),
                   [("C34k", "C24k"), ("H34k", "H24k")], None, PILOT_T)
    dump(out / "s1_curve.json", curve)
    seeds = decide(seg, load_runs(sv, {f"{a}_s{s}": (a, s) for a in ("H24k", "C34k") for s in (0, 1, 2)}),
                   [("C34k", "H24k")], ["C34k", "H24k"], None)
    dump(out / "s1_seeds.json", seeds)

    gv = hf / "stage2-grpo/val"
    best: dict[tuple[str, int], str] = {}
    for k, v in scores.items():
        m = re.match(r"s2/([HC])(ds|nods|ctl)(\d+)_s(\d)$", k)
        if m:
            key = (m[1] + m[2], int(m[4]))
            if key not in best or v[0] > scores[f"s2/{best[key]}"][0]:
                best[key] = k[3:]
    dump(out / "s2_best.json", {f"{a}_s{s}": {"checkpoint": n, "val": scores[f"s2/{n}"]} for (a, s), n in sorted(best.items())})
    s2 = decide(seg, load_runs(gv, {n: k for k, n in best.items()}),
                [("Hds", "Hctl"), ("Hds", "Hnods"), ("Hnods", "Hctl"), ("Cds", "Cctl"), ("Cds", "Cnods"),
                 ("Cnods", "Cctl"), ("Cds", "Hds")], None, 0.0)
    dump(out / "s2.json", s2)

    print("\n## Val (×100: score, with task, no task)")
    for k, v in scores.items():
        print(f"{k:28s} {v[0]:6.2f} {v[1]:6.2f} {v[2]:6.2f}")
    for name, res in (("pilot", pilot), ("s1 curve", curve), ("s1 seeds", seeds), ("s2", s2)):
        print(f"\n## {name} (T={res['T']})")
        for c, r in res["comparisons"].items():
            print(f"{c:16s} {100 * r['diff']:+6.2f} [{100 * r['ci95'][0]:+.2f}, {100 * r['ci95'][1]:+.2f}] "
                  f"beats={r['beats']} task {100 * r['diff_task']:+.2f} notask {100 * r['diff_notask']:+.2f}")


# ---------------------------------------------------------------- test
def test_part(hf: Path, out: Path, clusters: dict) -> None:
    root = hf / "test/egolabel-bench"
    wsub: dict[str, set] = {}
    eps: dict[str, list[str]] = {}
    for sid, sub, ep in clusters["wgo"]:
        wsub.setdefault(sub, set()).add(ep)
        eps.setdefault(ep, []).append(sid)
    tasks: dict[str, list[str]] = {}
    for sid, task in clusters["fineart100"]:
        tasks.setdefault(task, []).append(sid)
    wfull = {k: sorted(v) for k, v in wsub.items()}
    ffull = sorted(tasks)

    def load(n):
        return {c: verdicts(root / c[0] / c[1] / n / "judged.jsonl") for c in CELLS}

    def cells(d, w, f):
        res = []
        for c in CELLS:
            v = d[c]
            if c[0] == "wgo":
                accs = []
                for e in w.values():
                    x = [v[i] for ep in e for i in eps[ep]]
                    accs.append(sum(x) / len(x))
                res.append(100 * sum(accs) / len(accs))
            else:
                x = [v[i] for t in f for i in tasks[t]]
                res.append(100 * sum(x) / len(x))
        return res

    def run(groups, pairs, path, title):
        D = {n: load(n) for g in groups.values() for n in g}

        def gscore(g, w, f):
            cs = [cells(D[n], w, f) for n in groups[g]]
            m = [sum(x[i] for x in cs) / len(cs) for i in range(4)]
            return sum(m) / 4, m
        res = {"checkpoints": {}, "groups": {}, "compare": {}}
        for n, d in D.items():
            c = cells(d, wfull, ffull)
            res["checkpoints"][n] = [round(sum(c) / 4, 2)] + [round(x, 2) for x in c]
        for g in groups:
            s, m = gscore(g, wfull, ffull)
            res["groups"][g] = [round(s, 2)] + [round(x, 2) for x in m]
        rng = random.Random(0)
        draws = [({k: [rng.choice(v) for _ in v] for k, v in wfull.items()}, [rng.choice(ffull) for _ in ffull])
                 for _ in range(1000)]
        for a, b in pairs:
            sa, ma = gscore(a, wfull, ffull)
            sb, mb = gscore(b, wfull, ffull)
            ds = sorted(gscore(a, w, f)[0] - gscore(b, w, f)[0] for w, f in draws)
            lo, hi = ds[25], ds[974]
            res["compare"][f"{a} vs {b}"] = {"diff": round(sa - sb, 2), "ci95": [round(lo, 2), round(hi, 2)],
                                             "clear": lo > 0 or hi < 0, "cells": [round(x - y, 2) for x, y in zip(ma, mb)]}
        dump(path, res)
        print(f"\n## {title} (score; WGO task, WGO no task, FineART task, FineART no task)")
        for n, v in res["checkpoints"].items():
            print(f"{n:18s} " + " ".join(f"{x:5.1f}" for x in v))
        for g, v in res["groups"].items():
            print(f"MEAN {g:18s} " + " ".join(f"{x:5.1f}" for x in v))
        for c, r in res["compare"].items():
            print(f"{c:36s} {r['diff']:+6.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] {'clear' if r['clear'] else ''} "
                  f"cells {' '.join(f'{x:+.1f}' for x in r['cells'])}")

    run(TEST_GROUPS, TEST_PAIRS, out / "test.json", "Test, distill-v3 checkpoints")
    groups = {"final cleaned": TEST_GROUPS["GRPO DS cleaned"], "final human": TEST_GROUPS["GRPO DS human"], **REFS}
    pairs = [(a, b) for a in ("final cleaned", "final human") for b in groups if b not in ("final cleaned", "final human")]
    run(groups, pairs, out / "test_refs.json", "Test, final models and other labelers")


def dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf", type=Path, required=True, help="local copy of the HF dataset TieuDaoChanNhan/egolabel-v3")
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--skip-val", action="store_true")
    ap.add_argument("--skip-test", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.skip_val:
        val_part(args.hf, args.out, read_jsonl(HERE / "results/val_segments.jsonl"))
    if not args.skip_test:
        test_part(args.hf, args.out, json.loads((HERE / "results/test_clusters.json").read_text(encoding="utf-8")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
