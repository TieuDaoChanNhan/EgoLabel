"""Summarize the judged labels of the RoboCerebra label check into results/label_check.json.

    python downstream/rc/label_check.py
"""
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODELS = {"ours": "B", "qwen36": "qwen36", "base": "base4b"}


def rows(name):
    with gzip.open(HERE / "results" / f"judged_{name}.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


out = {"demonstrations": 98, "bar_percent": 60.0, "models": {}}
for key, name in MODELS.items():
    r = rows(name)
    n, k = len(r), sum(bool(x["match"]) for x in r)
    out["models"][key] = {"segments": n, "matched": k, "percent": 100.0 * k / n}
assert len({m["segments"] for m in out["models"].values()}) == 1
(HERE / "results" / "label_check.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print(json.dumps(out["models"]))
