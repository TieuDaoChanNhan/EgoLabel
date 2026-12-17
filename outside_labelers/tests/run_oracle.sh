#!/usr/bin/env bash
# CPU end-to-end test of the lerobot-annotate path on all converted datasets (100 episodes).
# A stand-in VLM answers with the GOLD segments (tests/fake_vlm_server.py), lerobot-annotate runs
# with the exact flags of gpu_1_annotate.sh, and lerobot_readback.py reads the result back. If the
# conversion, the tool's time handling and the read-back are right, every gold label comes back.
#   bash tests/run_oracle.sh          ->  $EXT/oracle/{preds.jsonl,boundaries.json,check.json}
# The boundaries.json it writes is the cut-quality ceiling quoted in the README.
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/../common.sh"
O=$EXT/oracle; PORT=18001
rm -rf "$O"; mkdir -p "$O/ann"
"$PY" "$OUT_DIR/tests/fake_vlm_server.py" --port $PORT --gold "$WGO/segments.jsonl" --log "$O/requests.jsonl" &
SRV=$!; trap 'kill $SRV 2> /dev/null' EXIT; sleep 2
annotate_flags "http://127.0.0.1:$PORT/v1" oracle 4
for src in "$LR"/wgo-*; do
  d=$O/ann/$(basename "$src"); cp -r "$src" "$d"
  "$PY" "$OUT_DIR/tests/oracle_annotate.py" "$d" --root="$d" "${ANN_FLAGS[@]}" > "$O/annotate_$(basename "$d").log" 2>&1 \
    && echo "ORACLE|$(basename "$d") ok" || { echo "ORACLE|$(basename "$d") FAILED"; tail -5 "$O/annotate_$(basename "$d").log"; }
done
"$PY" "$OUT_DIR/lerobot_readback.py" --root "$WGO" --annotated "$O/ann" --out "$O/preds.jsonl" > "$O/readback.json"
"$PY" - "$WGO/segments.jsonl" "$O" <<'PYEOF'
import json, sys
from collections import Counter, defaultdict

def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]

gold = {g["segment_id"]: g for g in rows(sys.argv[1])}
out_dir = sys.argv[2]
preds = {p["segment_id"]: p for p in rows(f"{out_dir}/preds.jsonl")}
reqs = [r for r in rows(f"{out_dir}/requests.jsonl") if r["oracle"]]
by_subset, wrong = defaultdict(Counter), []
for sid, g in gold.items():
    c = by_subset[g["subset"]]
    c["segments"] += 1
    label = preds.get(sid, {}).get("label")
    if label == g["label"]:
        c["label_exact"] += 1
    else:
        wrong.append((sid, label, g["label"]))
check = {"by_subset": by_subset, "requests": len(reqs),
         "requests_without_images": sum(r["images"] == 0 for r in reqs),
         "image_count_mismatch": sum(r["images"] != r["oracle"]["images"] for r in reqs),
         "wrong": wrong, "boundaries": json.load(open(f"{out_dir}/boundaries.json"))}
json.dump(check, open(f"{out_dir}/check.json", "w"), indent=1)
print(json.dumps({k: v for k, v in check.items() if k != "wrong"}, indent=1))
print(f"ORACLE|{len(gold) - len(wrong)}/{len(gold)} gold labels came back exactly")
for sid, got, want in wrong[:15]:
    print(f"  {sid}: {got!r} != {want!r}")
PYEOF
