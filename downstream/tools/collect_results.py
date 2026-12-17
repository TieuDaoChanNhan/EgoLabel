"""Turn the raw output of one LIBERO test into a small table that can be committed.

    python downstream/tools/collect_results.py goal <local_log_dir> <out_dir>
    python downstream/tools/collect_results.py para <output_dir> <out_dir>

goal  reads the `EVAL-libero_goal-*.txt` log written by VLA-Adapter's LIBERO-Goal test
      (downstream/eval/libero_goal.py) in <local_log_dir>.
para  reads the `eval*.json` files written by LIBERO-Para's eval_vla_adapter.py in <output_dir>.
      These hold every action and robot state (hundreds of MB); only the outcome of each episode is kept.

Both write <out_dir>/episodes.csv (one row per episode) and <out_dir>/summary.json (overall success and
success per task, or per kind of rewording for LIBERO-Para).
"""

from __future__ import annotations

import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path


def rate(ok: int, n: int) -> dict:
    return {"successes": ok, "episodes": n, "success_rate": round(100 * ok / n, 1) if n else None}


def goal(src: Path) -> tuple[list[dict], dict]:
    logs = sorted(src.glob("EVAL-libero_goal-*.txt"))
    if len(logs) != 1:
        raise SystemExit(f"expected one EVAL-libero_goal-*.txt in {src}, found {len(logs)}")
    rows, task, k = [], None, defaultdict(int)
    for line in logs[0].read_text().splitlines():
        if line.startswith("Task: "):
            task = line[len("Task: "):].strip()
        elif line.startswith("Success: ") and task is not None:
            k[task] += 1
            rows.append({"task": task, "trial": k[task], "success": int(line.split()[1] == "True")})
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["task"]][0] += r["success"]; by[r["task"]][1] += 1
    summary = {"test": "LIBERO-Goal", **rate(sum(r["success"] for r in rows), len(rows)),
               "per_task": {t: rate(*v) for t, v in sorted(by.items())}}
    return rows, summary


def para(src: Path) -> tuple[list[dict], dict]:
    files = sorted(src.glob("eval*.json"), key=lambda p: int(re.sub(r"\D", "", p.stem) or 0))
    if not files:
        raise SystemExit(f"no eval*.json in {src}")
    rows = []
    for f in files:
        d = json.loads(f.read_text())
        for e in d["episodes"]:
            kind = f'{e["paraphrase_type"]}_{"+".join(e["categories"])}_{"+".join(e["subcategories"])}'
            rows.append({"eval_id": d["eval_id"], "bddl_file": e["bddl_file"], "kind": kind,
                         "instruction": e["paraphrased_instruction"], "success": int(bool(e["success"])),
                         "steps": e["num_steps"]})
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[r["kind"]][0] += r["success"]; by[r["kind"]][1] += 1
    summary = {"test": "LIBERO-Para", **rate(sum(r["success"] for r in rows), len(rows)),
               "per_kind": {t: rate(*v) for t, v in sorted(by.items())}}
    return rows, summary


def main() -> int:
    if len(sys.argv) != 4 or sys.argv[1] not in ("goal", "para"):
        print(__doc__); return 2
    rows, summary = (goal if sys.argv[1] == "goal" else para)(Path(sys.argv[2]))
    out = Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    with open(out / "episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"{summary['test']}: {summary['successes']}/{summary['episodes']} = {summary['success_rate']}% -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
