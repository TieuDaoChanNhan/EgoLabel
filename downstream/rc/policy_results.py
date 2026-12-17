"""Collect the evaluation result files of the two policies into results/policy.json (success rates in percent).

    python downstream/rc/policy_results.py

Expects the *_results.json files copied from the VMs to results/eval/<dataset|ours>/<ideal|others>.json
(90k runs: results/eval90k/). A policy is
reported only if its Ideal file holds 10 cases of 5 trials each with no case left out.
"""
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASES, TRIALS = 10, 5


def pct(r):
    return {"subtask": 100.0 * r["subtask_rate"], "episode": 100.0 * r["success_rate"],
            "subtasks": [r["agent_subtasks"], r["possible_subtasks"]], "episodes": [r["successes"], r["episodes"]]}


out, per_case = {}, {}
for arm in ("dataset", "ours"):
    d = json.loads((HERE / "results" / "eval" / arm / "ideal.json").read_text(encoding="utf-8"))
    cases = d["detailed_task_results"]
    assert len(cases) == CASES and all(c["episodes"] == TRIALS and "error" not in c for c in cases), \
        f"{arm}: incomplete Ideal evaluation"
    out[arm] = pct(d["results_by_task_type"]["Ideal"])
    per_case[arm] = {c["case_name"]: (c["agent_subtasks"], c["possible_subtasks"]) for c in cases}
    rest = HERE / "results" / "eval" / arm / "others.json"
    if rest.exists():
        other = json.loads(rest.read_text(encoding="utf-8"))
        out[arm]["by_type"] = {k: pct(v) for k, v in other["results_by_task_type"].items()}
# Dataset minus ours in subtask success (points). The 5 trials of a case start from the same state and mostly end
# alike, so the unit of resampling is the case (paired bootstrap over the 10 cases).
names = sorted(per_case["dataset"])
assert names == sorted(per_case["ours"])


def diff(sample):
    total = sum(per_case["dataset"][c][1] for c in sample)
    return 100.0 * sum(per_case["dataset"][c][0] - per_case["ours"][c][0] for c in sample) / total


rng = random.Random(0)
draws = sorted(diff([rng.choice(names) for _ in names]) for _ in range(10000))
out["difference"] = {"subtask": diff(names), "ci95": [draws[249], draws[9749]],
                     "cases_dataset_better": sum(per_case["dataset"][c][0] > per_case["ours"][c][0] for c in names),
                     "cases_ours_better": sum(per_case["dataset"][c][0] < per_case["ours"][c][0] for c in names),
                     "cases": len(names)}
for arm in ("dataset", "ours"):  # Ideal and the other five types pooled
    if "by_type" in out[arm]:
        parts = [out[arm]["subtasks"]] + [v["subtasks"] for v in out[arm]["by_type"].values()]
        done, total = (sum(x) for x in zip(*parts))
        out[arm]["all_types"] = {"subtask": 100.0 * done / total, "subtasks": [done, total], "types": len(parts)}
for arm in ("dataset", "ours"):  # the benchmark's Avg: unweighted mean of the six types
    if "by_type" in out[arm]:
        rates = [out[arm]["subtask"]] + [v["subtask"] for v in out[arm]["by_type"].values()]
        assert len(rates) == 6
        out[arm]["avg"] = sum(rates) / 6
# The longer 90k runs, per policy, as far as they exist (results/eval90k/<arm>/).
for arm in ("dataset", "ours"):
    d90 = HERE / "results" / "eval90k" / arm
    if not (d90 / "others.json").exists():
        continue
    types = {}
    for name in ("ideal", "others"):
        types.update(json.loads((d90 / f"{name}.json").read_text(encoding="utf-8"))["results_by_task_type"])
    assert len(types) == 6
    rates = {k: pct(v) for k, v in types.items()}
    out[arm]["steps90k"] = {"by_type": rates, "avg": sum(v["subtask"] for v in rates.values()) / 6}
(HERE / "results" / "policy.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print(json.dumps({a: out[a]["subtask"] for a in ("dataset", "ours")}), json.dumps(out["difference"]))
