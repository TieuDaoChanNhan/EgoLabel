"""Counts FineART-100 test segments where the final EgoLabel run is accepted by the judge and neither the
untrained Qwen3-VL-4B nor Qwen3.6-27B is (task given), and lists them. The examples figure uses two of them.

usage: python select_examples.py raw/v4/test/bfull/fineart100-task/judged.jsonl.gz \
           benchmark/results/egolabel-bench/fineart100/task/qwen3vl4b/judged.jsonl \
           benchmark/results/egolabel-bench/fineart100/task/qwen36-27b/judged.jsonl
"""
import gzip, json, sys


def load(p):
    o = gzip.open if p.endswith(".gz") else open
    return {r["id"]: r["match"] for r in map(json.loads, (l for l in o(p, "rt", encoding="utf-8") if l.strip()))}


ego, base, q = (load(p) for p in sys.argv[1:4])
ok = [i for i in ego if ego[i] and not base[i] and not q[i]]
print(f"{len(ok)} of {len(ego)} segments ({100 * len(ok) / len(ego):.1f}%)")
for i in sorted(ok):
    print(i)
