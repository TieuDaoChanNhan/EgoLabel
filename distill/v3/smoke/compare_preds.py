"""Smoke test: share of segments where two label files (e.g. LoRA-served vs merged-served) give the same label."""
import json
import sys

a, b = ({r["segment_id"]: r.get("label", "") for r in map(json.loads, open(p, encoding="utf-8"))} for p in sys.argv[1:3])
common = [k for k in a if k in b]
same = sum(a[k].strip().lower() == b[k].strip().lower() for k in common)
print(f"COMPARE|{sys.argv[1]} vs {sys.argv[2]}: same {same}/{len(common)}" + (f" = {same / len(common):.3f}" if common else ""))
