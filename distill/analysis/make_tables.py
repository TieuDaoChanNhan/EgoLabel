"""Print every table of distill/REPORT.md from the committed files in distill/results/ (CPU only).

    python distill/analysis/make_tables.py [--results distill/results]

Accuracies are in %, intervals are 95% bootstrap intervals over episodes (2,000 draws, seed 0)
as written by benchmark/score.py and benchmark/compare.py.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

ARMS = ("human", "cleaned")
WGO_SAMPLES = (12000, 16000, 24000)
VAL_SAMPLES = (1000, 2000, 4000, 8000, 12000, 16000, 24000)
WGO_SUBSETS = ("galaxea", "homer", "robointer_droid")
VAL_SOURCES = ("hdepic", "robointer", "galaxea")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def ci(c: list[float]) -> str:
    return f"[{100 * c[0]:.1f}, {100 * c[1]:.1f}]"


def signed(x: float) -> str:
    return f"{100 * x:+.1f}"


def name(arm: str, n: int) -> str:
    return f"{arm}_s0_{n}"


def wgo_tables(d: Path) -> None:
    print("## WGO-Bench: accuracy by model\n")
    print("| Model | Subset average | Pooled | galaxea | homer | robointer_droid |")
    print("|---|---|---|---|---|---|")
    models = ["base"] + [name(a, n) for a in ARMS for n in WGO_SAMPLES]
    for m in models:
        s = load(d / f"score_{m}.json")
        sub = " | ".join(pct(s["per_subset"][k]["acc"]) for k in WGO_SUBSETS)
        print(f"| {m} | {pct(s['subset_avg'])} {ci(s['subset_avg_ci95'])} | {pct(s['pooled'])} {ci(s['pooled_ci95'])} | {sub} |")
    print("\n## WGO-Bench: paired comparisons (a − b)\n")
    print("| a | b | Subset average | Clear | Pooled | Clear | only a / only b right |")
    print("|---|---|---|---|---|---|---|")
    for f in sorted(d.glob("compare_*.json")):
        c = load(f)
        a, b = f.stem[len("compare_"):].split("_vs_")
        bs, bp = c["bootstrap"]["subset_avg"], c["bootstrap"]["pooled"]
        print(f"| {a} | {b} | {signed(c['diff_subset_avg'])} {ci(bs['ci95'])} | {'yes' if bs['clear'] else 'no'} "
              f"| {signed(c['diff_pooled'])} {ci(bp['ci95'])} | {'yes' if bp['clear'] else 'no'} "
              f"| {c['only_a_right']} / {c['only_b_right']} |")
    print("\n## WGO-Bench: mean predicted label length (words)\n")
    print("| Model | " + " | ".join(WGO_SUBSETS) + " |")
    print("|---|" + "---|" * len(WGO_SUBSETS))
    gold: dict[str, list[int]] = {k: [] for k in WGO_SUBSETS}
    for line in (d / "judged_base.jsonl").read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            gold[subset_of(r["id"])].append(len(r["gold_label"].split()))
    print("| gold | " + " | ".join(f"{statistics.mean(gold[k]):.1f}" for k in WGO_SUBSETS) + " |")
    for m in models:
        lens: dict[str, list[int]] = {k: [] for k in WGO_SUBSETS}
        for line in (d / f"preds_{m}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                lens[subset_of(r["segment_id"])].append(len((r.get("label") or "").split()))
        print(f"| {m} | " + " | ".join(f"{statistics.mean(lens[k]):.1f}" for k in WGO_SUBSETS) + " |")


def subset_of(segment_id: str) -> str:
    head = segment_id.split("/")[0]
    for k in WGO_SUBSETS:
        if head.startswith(k.split("_")[0]):
            return k
    raise ValueError(segment_id)


def val_tables(d: Path) -> None:
    base = load(d / "score_base.json")
    print("\n## Validation: average over the three sources\n")
    print("| Arm | zero-shot | " + " | ".join(f"{n // 1000}k" for n in VAL_SAMPLES) + " |")
    print("|---|---|" + "---|" * len(VAL_SAMPLES))
    for a in ARMS:
        row = [pct(load(d / f"score_{name(a, n)}.json")["subset_avg"]) for n in VAL_SAMPLES]
        print(f"| {a} | {pct(base['subset_avg'])} | " + " | ".join(row) + " |")
    print("\n## Validation: by source\n")
    print("| Model | " + " | ".join(VAL_SOURCES) + " | average | interval |")
    print("|---|" + "---|" * (len(VAL_SOURCES) + 2))
    for m in ["base"] + [name(a, n) for a in ARMS for n in VAL_SAMPLES]:
        s = load(d / f"score_{m}.json")
        src = " | ".join(pct(s["per_subset"][k]["acc"]) for k in VAL_SOURCES)
        print(f"| {m} | {src} | {pct(s['subset_avg'])} | {ci(s['subset_avg_ci95'])} |")


def train_tables(d: Path) -> None:
    print("\n## Training: mean loss per 125 optimizer steps (2,000 samples)\n")
    print("| Steps | " + " | ".join(ARMS) + " |")
    print("|---|" + "---|" * len(ARMS))
    logs = {}
    for a in ARMS:
        rows = [json.loads(l) for l in (d / f"{a}_s0" / "train_log.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        by_step = {r["step"]: r for r in rows}  # a resumed run logs a few steps twice; keep the last
        logs[a] = by_step
    last = max(max(v) for v in logs.values())
    for lo in range(0, last, 125):
        cells = []
        for a in ARMS:
            xs = [r["loss"] for s, r in logs[a].items() if lo < s <= lo + 125]
            cells.append(f"{statistics.mean(xs):.3f}" if xs else "")
        print(f"| {lo + 1}–{lo + 125} | " + " | ".join(cells) + " |")


# The two GRPO runs: same start, segments and settings; the second skips segments whose 8 labels
# all get the same reward (dynamic sampling, DS). Its step 240 is the final model of the report.
GRPO_RUNS = (("cleaned12k_s0", "GRPO without DS"), ("cleaned12k_ds_s0", "GRPO with DS"))
GRPO_STEPS = (80, 160, 240)
GRPO_START = "cleaned_s0_12000"
# A label that chains a second action ("pick up the cup and place it on the tray"). A heuristic:
# "and"/"then" followed, within one word, by one of the common manipulation verbs.
SECOND_ACTION = re.compile(
    r"\b(and|then)\s+(\w+\s+)?(put|place|pick|pour|open|close|insert|move|turn|wipe|push|pull|take|hold|"
    r"lift|grab|cut|stir|drop|return|scrub|wash|rinse)\w*\b|, then")


def two_actions(label: str) -> bool:
    return bool(SECOND_ACTION.search((label or "").lower()))


def read_rows(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def val_source(segment_id: str) -> str:
    return segment_id.split("/")[0]


def compare_row(f: Path) -> str:
    c = load(f)
    bs, bp = c["bootstrap"]["subset_avg"], c["bootstrap"]["pooled"]
    return (f"{signed(c['diff_subset_avg'])} {ci(bs['ci95'])} {'(clear)' if bs['clear'] else ''} | "
            f"{signed(c['diff_pooled'])} {ci(bp['ci95'])} {'(clear)' if bp['clear'] else ''}")


def grpo_tables(results: Path) -> None:
    g = results / "grpo"
    chk = load(g / "check_judge.json")
    print("\n## GRPO: reward-judge check (re-judging 32B validation verdicts)\n")
    print("| Pairs | Agreement | Kappa | False accept | False reject | Pass |")
    print("|---|---|---|---|---|---|")
    print(f"| {chk['pairs']} | {pct(chk['agreement'])} | {chk['kappa']:.2f} | {pct(chk['false_accept'])} "
          f"| {pct(chk['false_reject'])} | {chk['pass']} |")

    for run, title in GRPO_RUNS:
        log = read_rows(g / "train" / run / "train_log.jsonl")
        seg = read_rows(g / "train" / run / "segment_rewards.jsonl")
        print(f"\n## GRPO: training, {title}, per 40 steps\n")
        print("| Steps | Reward | Words | Valid JSON | Segments tried per step | With a signal | All 8 wrong | All 8 right |")
        print("|---|---|---|---|---|---|---|---|")
        for lo in range(0, 240, 40):
            rows = [r for r in log if lo < r["step"] <= lo + 40]
            ss = [s["rewards"] for s in seg if lo < s["step"] <= lo + 40]
            zero = sum(all(x == 0 for x in r) for r in ss) / len(ss)
            one = sum(all(x == 1 for x in r) for r in ss) / len(ss)
            print(f"| {lo + 1}–{lo + 40} | {statistics.mean(r['reward'] for r in rows):.3f} "
                  f"| {statistics.mean(r['words'] for r in rows):.1f} | {pct(statistics.mean(r['json_ok'] for r in rows))} "
                  f"| {len(ss) / len(rows):.1f} | {pct(1 - zero - one)} | {pct(zero)} | {pct(one)} |")
        steps_with_signal = {s["step"] for s in seg if len(set(s["rewards"])) > 1}
        print(f"\nSegments tried: {len(seg)}; steps without any update: {len(log) - len(steps_with_signal)}; "
              f"training time: {log[-1]['elapsed_min']:.0f} min for {log[-1]['step']} steps")

    print("\n## GRPO: validation (32B judge), against the original and the cleaned references\n")
    print("| Model | Original: average | Original: pooled | Cleaned: average | Cleaned: pooled |")
    print("|---|---|---|---|---|")
    models = [(GRPO_START, results / "val")] + [(f"grpo_{run}_{n}", g / "val") for run, _ in GRPO_RUNS for n in GRPO_STEPS]
    for m, vo in models:
        o, c = load(vo / f"score_{m}.json"), load(g / "val_cleaned" / f"score_{m}.json")
        print(f"| {m} | {pct(o['subset_avg'])} | {pct(o['pooled'])} | {pct(c['subset_avg'])} | {pct(c['pooled'])} |")
    print("\n| Comparison | Reference | Average | Pooled |")
    print("|---|---|---|---|")
    finals = [f"grpo_{run}_240" for run, _ in GRPO_RUNS]
    for folder, ref in (("val", "original"), ("val_cleaned", "cleaned")):
        for run, _ in GRPO_RUNS:
            for n in GRPO_STEPS:
                print(f"| grpo_{run}_{n} − {GRPO_START} | {ref} | "
                      + compare_row(g / folder / f"compare_grpo_{run}_{n}_vs_{GRPO_START}.json") + " |")
        print(f"| {finals[1]} − {finals[0]} | {ref} | "
              + compare_row(g / folder / f"compare_{finals[1]}_vs_{finals[0]}.json") + " |")
    print(f"| {finals[1]} − cleaned_s0_24000 | original | "
          + compare_row(g / "val" / f"compare_{finals[1]}_vs_cleaned_s0_24000.json") + " |")

    print("\n## GRPO: WGO-Bench\n")
    print("| Model | Subset average | Pooled | galaxea | homer | robointer_droid |")
    print("|---|---|---|---|---|---|")
    for m, d in [("base", results / "wgo"), (GRPO_START, results / "wgo"), ("cleaned_s0_24000", results / "wgo")] \
            + [(f, g / "wgo") for f in finals]:
        s = load(d / f"score_{m}.json")
        sub = " | ".join(pct(s["per_subset"][k]["acc"]) for k in WGO_SUBSETS)
        print(f"| {m} | {pct(s['subset_avg'])} {ci(s['subset_avg_ci95'])} | {pct(s['pooled'])} {ci(s['pooled_ci95'])} | {sub} |")
    print("\n| Comparison | Subset average | Pooled |")
    print("|---|---|---|")
    for f in finals:
        for b in (GRPO_START, "base"):
            print(f"| {f} − {b} | " + compare_row(g / "wgo" / f"compare_{f}_vs_{b}.json") + " |")
    print(f"| {finals[1]} − {finals[0]} | " + compare_row(g / "wgo" / f"compare_{finals[1]}_vs_{finals[0]}.json") + " |")
    # Computed on a CPU after the test, with episodes read from the segment ids (episode = text before "/").
    for b in ("cleaned_s0_24000", "teacher_qwen36_27b"):
        print(f"| {finals[1]} − {b} | " + compare_row(g / "wgo" / f"compare_{finals[1]}_vs_{b}.json") + " |")

    print("\n## GRPO: label form and accuracy on the same segments\n")
    print("| Set | Subset | Model | Words | Two actions | Its two-action labels: n, its acc, start acc on the same segments |")
    print("|---|---|---|---|---|---|")
    for title, d_start, d_grpo, sub_of, subsets in (("validation (original)", results / "val", g / "val", val_source, VAL_SOURCES),
                                                     ("WGO-Bench", results / "wgo", g / "wgo", subset_of, WGO_SUBSETS)):
        start = {r["id"]: r for r in read_rows(d_start / f"judged_{GRPO_START}.jsonl")}
        for k in subsets:
            ids = [i for i in start if sub_of(i) == k]
            gold = [start[i]["gold_label"] or "" for i in ids]
            print(f"| {title} | {k} | gold | {statistics.mean(len(t.split()) for t in gold):.1f} "
                  f"| {pct(sum(map(two_actions, gold)) / len(gold))} | |")
            for m, d in [(GRPO_START, d_start)] + [(f, d_grpo) for f in finals]:
                rows = {r["id"]: r for r in read_rows(d / f"judged_{m}.jsonl")}
                labels = [rows[i]["pred_label"] or "" for i in ids]
                two = [i for i in ids if two_actions(rows[i]["pred_label"])]
                extra = ""
                if m != GRPO_START and two:
                    extra = (f"{len(two)}, {pct(sum(bool(rows[i]['match']) for i in two) / len(two))}, "
                             f"{pct(sum(bool(start[i]['match']) for i in two) / len(two))}")
                print(f"| {title} | {k} | {m} | {statistics.mean(len(t.split()) for t in labels):.1f} "
                      f"| {pct(len(two) / len(ids))} | {extra} |")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=Path(__file__).resolve().parents[1] / "results")
    args = ap.parse_args()
    wgo_tables(args.results / "wgo")
    val_tables(args.results / "val")
    train_tables(args.results / "train")
    grpo_tables(args.results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
