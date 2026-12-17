"""Turn raw run files into the small JSON files the paper reads (derived/*.json).

    python paper/derive.py

raw/ holds the files as the runs wrote them (API cost records, training logs, judge scores). Nothing here
calls a model or a judge: it only adds up costs and hours and averages scores.
"""

import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"
OUT = HERE / "derived"


def jsonl(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write(name, data):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"DERIVE|{name}|{json.dumps(data)[:200]}")


def teacher_cost():
    files = sorted((RAW / "teacher_cost").glob("neon-*.costs.jsonl.gz"))
    train = [r for f in files for r in jsonl(f)]
    test = jsonl(RAW / "teacher_cost" / "benchmark_test.costs.jsonl.gz")
    t_usd, b_usd = sum(r["cost_usd"] for r in train), sum(r["cost_usd"] for r in test)
    write("teacher_cost", {
        "training_labels": len(train), "training_usd": round(t_usd, 2),
        "benchmark_labels": len(test), "benchmark_usd": round(b_usd, 2),
        "benchmark_usd_per_1000": round(1000 * b_usd / len(test), 2),
    })


def train_hours():
    """Wall time of a log that may span resumes (elapsed_min restarts at each resume), times the GPUs used."""
    out, total = {}, 0.0
    for run, gpus in [("s1-cleaned-s0", 1), ("s2-cleaned-ds-s1", 2)]:
        minutes, prev = 0.0, None
        for r in jsonl(RAW / "train_logs" / f"{run}.train_log.jsonl.gz"):
            if prev is not None and r["elapsed_min"] < prev:
                minutes += prev
            prev = r["elapsed_min"]
        minutes += prev
        out[run] = {"wall_hours": round(minutes / 60, 2), "gpus": gpus, "gpu": "A100 40GB"}
        total += minutes / 60 * gpus
    out["total_gpu_hours"] = round(total, 1)
    write("train_hours", out)


def cell(path):
    return 100 * json.loads(path.read_text(encoding="utf-8"))["subset_avg"]


def val(folder, tag):
    t, n = cell(folder / f"score_{tag}_task.json"), cell(folder / f"score_{tag}_notask.json")
    return round((t + n) / 2, 2)


def followups():
    """Single-seed tests after the main study: student size (8B, 2B, 27B), the student rewriting the labels, the same
    two recipes on an open teacher's labels, and GRPO rewarded against the rewritten labels."""
    runs = [  # key, test folder, val folder, val tag
        ("size_8b", "a8b", "a8b", "g480"),
        ("size_2b", "a2b", "a2b", "g480"),
        ("rewrite_control", "ctrl", "b4", "ctrlg240"),
        ("rewrite_student", "b2", "b4", "b2g240"),
        ("rewrite_student_full", "bfull", "bfull", "g480"),
        ("open_direct", "odirect", "odirect", "g480"),
        ("open_relabel", "orelabel", "orelabel", "g480"),
        ("relabel_reward", "rwreward", "rwreward", "g480"),
        ("student_27b", "s27b", "s27b", "s2123"),
    ]
    out = {}
    for key, test, vdir, tag in runs:
        base = RAW / "v4" / "test" / test
        cells = [cell(base / f"{ds}-{mode}" / "score.json")
                 for ds in ("wgo", "fineart100") for mode in ("task", "notask")]
        out[key] = {"val": val(RAW / "v4" / "val" / vdir, tag), "test_cells": [round(c, 3) for c in cells],
                    "test": round(sum(cells) / 4, 3)}
    write("followups", out)


def flora_native():
    """Flora's captioner with its own input (up to 64 frames and context) on all four test cells. The WGO cell
    with the task given was scored earlier (results/wgo_flora_native.json); the other three are in raw/v4/test."""
    base = RAW / "v4" / "test" / "flora_native"
    wt = 100 * json.loads((HERE / "results" / "wgo_flora_native.json").read_text(encoding="utf-8"))["subset_avg"]
    cells = [wt] + [cell(base / c / "score.json") for c in ("wgo-notask", "fineart100-task", "fineart100-notask")]
    # FineART-100, task given: how often a label starts with a pick-up and names a hand (gold labels do neither)
    import re
    starts = re.compile(r"^\s*(pick|grasp|grab)", re.I)
    hand = re.compile(r"\b(left|right|both) (hand|arm|gripper)s?\b", re.I)
    places = re.compile(r"\b(place|put|set|insert|move|transfer|position|arrange|stack|align)", re.I)
    style = {}
    for key, folder in [("flora_native", "flora_native"), ("relabeled", "bfull")]:
        labels = [r["pred_label"] for r in jsonl(RAW / "v4" / "test" / folder / "fineart100-task" / "judged.jsonl.gz")]
        style[key] = {"pick_start_pct": round(100 * sum(bool(starts.match(t)) for t in labels) / len(labels), 1),
                      "pick_only_pct": round(100 * sum(bool(starts.match(t)) and not places.search(t)
                                                       for t in labels) / len(labels), 1),
                      "names_hand_pct": round(100 * sum(bool(hand.search(t)) for t in labels) / len(labels), 1)}
    write("flora_native_bench", {"test_cells": [round(c, 3) for c in cells], "test": round(sum(cells) / 4, 3),
                                 "fineart_task_style": style})


def test_sets():
    """How the two test sets cut a pick-and-place: share of gold labels that start with a pick-up or a placing
    action, per set (the gold labels are the same in every run; read from one run's verdicts)."""
    import re
    pick = re.compile(r"^\s*(pick|grasp|grab|take|lift)", re.I)
    place = re.compile(r"^\s*(put|place|insert|set|drop|move|transfer)", re.I)
    out = {}
    for ds in ("wgo", "fineart100"):
        gold = [r["gold_label"] for r in jsonl(RAW / "v4" / "test" / "bfull" / f"{ds}-task" / "judged.jsonl.gz")]
        out[ds] = {"segments": len(gold), "gold_pick_start_pct": round(100 * sum(bool(pick.match(t)) for t in gold) / len(gold), 1),
                   "gold_place_start_pct": round(100 * sum(bool(place.match(t)) for t in gold) / len(gold), 1)}
    write("test_sets", out)


if __name__ == "__main__":
    teacher_cost()
    train_hours()
    followups()
    flora_native()
    test_sets()
