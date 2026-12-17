"""Paired bootstrap intervals and label-opening shares for the follow-up runs, from judge verdicts.

    python paper/bootstrap_followups.py   # writes derived/followups_paired.json

Same resampling as distill/v3/reproduce.py (WGO episodes within each subset, FineART tasks, 1000 draws,
random seed 0). The verdicts of the main study are read from distill/v3/results/verdicts.tar.gz on branch
distill-v3; the follow-up verdicts are in raw/v4/test/.
"""

import gzip
import io
import json
import random
import re
import subprocess
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = [("wgo", "task"), ("wgo", "notask"), ("fineart100", "task"), ("fineart100", "notask")]
MAIN = {"main": ["v3-s2-Cds-s0", "v3-s2-Cds-s1"], "main_seed0": ["v3-s2-Cds-s0"],
        "teacher": ["neon-medium"], "qwen36": ["qwen36-27b"]}
FOLLOW = {"rewrite_full": "bfull", "rewrite_small": "b2", "control_small": "ctrl", "size_8b": "a8b", "size_2b": "a2b",
          "open_direct": "odirect", "open_relabel": "orelabel", "relabel_reward": "rwreward", "size_27b": "s27b"}
PAIRS = [("rewrite_full", "main"), ("rewrite_full", "main_seed0"), ("rewrite_full", "qwen36"),
         ("rewrite_full", "teacher"), ("rewrite_small", "control_small"),
         # 2x2: teacher (private Neon / open Qwen3.6-27B) x labels (as given / rewritten by the student)
         ("open_relabel", "open_direct"), ("open_direct", "main_seed0"), ("rewrite_full", "open_relabel"),
         ("open_direct", "qwen36"), ("open_relabel", "qwen36"),
         ("relabel_reward", "rewrite_full"), ("size_27b", "main_seed0"), ("size_27b", "qwen36")]


def git(*args):
    return subprocess.run(["git", *args], cwd=HERE, check=True, capture_output=True).stdout


def rows(text):
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def main():
    tar = tarfile.open(fileobj=io.BytesIO(git("show", "distill-v3:distill/v3/results/verdicts.tar.gz")), mode="r:gz")
    members = {m.name.lstrip("./"): m for m in tar.getmembers() if m.isfile()}
    clusters = json.loads(git("show", "distill-v3:distill/v3/results/test_clusters.json"))

    data = {}  # run name -> cell -> {segment id: verdict row}
    for name in {n for g in MAIN.values() for n in g}:
        data[name] = {c: rows(tar.extractfile(members[f"test/egolabel-bench/{c[0]}/{c[1]}/{name}/judged.jsonl"])
                              .read().decode("utf-8")) for c in CELLS}
    for name, folder in FOLLOW.items():
        data[name] = {c: rows(gzip.decompress((HERE / "raw" / "v4" / "test" / folder / f"{c[0]}-{c[1]}" /
                                               "judged.jsonl.gz").read_bytes()).decode("utf-8")) for c in CELLS}
    groups = {**MAIN, **{n: [n] for n in FOLLOW}}
    ok = {n: {c: {r["id"]: bool(r["match"]) for r in d[c]} for c in CELLS} for n, d in data.items()}

    wsub, eps, tasks = {}, {}, {}
    for sid, sub, ep in clusters["wgo"]:
        wsub.setdefault(sub, set()).add(ep)
        eps.setdefault(ep, []).append(sid)
    for sid, task in clusters["fineart100"]:
        tasks.setdefault(task, []).append(sid)
    wfull = {k: sorted(v) for k, v in wsub.items()}
    ffull = sorted(tasks)

    def cells(name, w, f):
        out = []
        for c in CELLS:
            v = ok[name][c]
            if c[0] == "wgo":
                accs = []
                for e in w.values():
                    x = [v[i] for ep in e for i in eps[ep]]
                    accs.append(sum(x) / len(x))
                out.append(100 * sum(accs) / len(accs))
            else:
                x = [v[i] for t in f for i in tasks[t]]
                out.append(100 * sum(x) / len(x))
        return out

    def group(g, w, f):
        cs = [cells(n, w, f) for n in groups[g]]
        m = [sum(x[i] for x in cs) / len(cs) for i in range(4)]
        return sum(m) / 4, m

    rng = random.Random(0)
    draws = [({k: [rng.choice(v) for _ in v] for k, v in wfull.items()}, [rng.choice(ffull) for _ in ffull])
             for _ in range(1000)]
    result = {"compare": {}, "openings": {}}
    for a, b in PAIRS:
        sa, ma = group(a, wfull, ffull)
        sb, mb = group(b, wfull, ffull)
        ds = sorted(group(a, w, f)[0] - group(b, w, f)[0] for w, f in draws)
        lo, hi = ds[25], ds[974]
        result["compare"][f"{a} vs {b}"] = {"diff": round(sa - sb, 2), "ci95": [round(lo, 2), round(hi, 2)],
                                            "clear": lo > 0 or hi < 0, "cells": [round(x - y, 2) for x, y in zip(ma, mb)]}
    # share of FineART-100 labels (task given) that start with pick / grasp / grab
    starts = re.compile(r"^\s*(pick|grasp|grab)", re.I)
    cell = ("fineart100", "task")
    for name in ["v3-s2-Cds-s0", "rewrite_full", "teacher", "gold"]:
        src = data["v3-s2-Cds-s0" if name == "gold" else ("neon-medium" if name == "teacher" else name)][cell]
        texts = [r["gold_label" if name == "gold" else "pred_label"] for r in src]
        result["openings"][name] = round(100 * sum(bool(starts.match(t)) for t in texts) / len(texts), 1)

    # share of FineART-100 labels (task given) that stop at the pick-up: they start with pick / grasp / grab and
    # name no placing action
    places = re.compile(r"\b(place|put|set|insert|move|transfer|position|arrange|stack|align)", re.I)
    result["pick_only"] = {}
    for name in ["v3-s2-Cds-s0", "rewrite_full"]:
        texts = [r["pred_label"] for r in data[name][cell]]
        result["pick_only"][name] = round(100 * sum(bool(starts.match(t)) and not places.search(t)
                                                    for t in texts) / len(texts), 1)
    log = (HERE / "raw" / "v4" / "rewrite_full.log").read_text(encoding="utf-8")
    n, differ = re.search(r"JUDGE\|(\d+) segments: .*?, (\d+) differ", log).groups()
    result["rewrite_labels"] = {"segments": int(n), "differ_pct": round(100 * int(differ) / int(n), 1)}
    for key, f in [("rewrite_labels_open", "rewrite_open.log"), ("rewrite_labels_grpo_pool", "rewrite_grpo_pool.log")]:
        m = re.search(r"JUDGE\|(\d+) segments: (\d+) rewrites kept .*?, (\d+) differ .*?teacher ([\d.]+)% -> new ([\d.]+)%",
                      (HERE / "raw" / "v4" / f).read_text(encoding="utf-8"))
        n, kept, differ, p0, p1 = m.groups()
        result[key] = {"segments": int(n), "kept_pct": round(100 * int(kept) / int(n), 1),
                       "differ_pct": round(100 * int(differ) / int(n), 1), "pick_starts": [float(p0), float(p1)]}

    (HERE / "derived" / "followups_paired.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    print("PAIRED|" + json.dumps(result))


if __name__ == "__main__":
    main()
