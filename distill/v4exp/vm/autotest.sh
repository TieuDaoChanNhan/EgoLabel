#!/usr/bin/env bash
# autotest.sh <machine: l40|5090>: after the training driver ends, pick on VAL (rule fixed here, before any test is run) the best
# checkpoint of each arm and run the 4-cell EgoLabel-Bench test ONCE for it.
set -uo pipefail
V=$HOME/v4; L=$V/logs/autotest.log; M=$HOME/v3/models; PY=$HOME/bench2/.venv-vllm/bin/python
log(){ echo "AT|$(date -u +%FT%TZ)|$*" | tee -a $L; }
if [ "$1" = l40 ]; then DONE="driver2 done"; W=$HOME/bw
  ARMS="a8b|$M/Qwen3-VL-8B-Instruct|a8b|sft8k=a8b-sft/adapter_step500,sft16k=a8b-sft/adapter_step1000,sftlast=a8b-sft/adapter_step1988,g80=a8b-grpo/adapter_step80,g160=a8b-grpo/adapter_step160,g240=a8b-grpo/adapter_step240,g320=a8b-grpo/adapter_step320,g400=a8b-grpo/adapter_step400,g480=a8b-grpo/adapter_step480"
else DONE="driver4 done"; W=$HOME/bv2
  ARMS="ctrl|$M/Qwen3-VL-4B-Instruct|b4|ctrlg80=ctrl-grpo/adapter_step80,ctrlg160=ctrl-grpo/adapter_step160,ctrlg240=ctrl-grpo/adapter_step240
b2|$M/Qwen3-VL-4B-Instruct|b4|b2g80=b2-grpo/adapter_step80,b2g160=b2-grpo/adapter_step160,b2g240=b2-grpo/adapter_step240
a2b|$M/Qwen3-VL-2B-Instruct|a2b|sft8k=a2b-sft/adapter_step500,g80=a2b-grpo/adapter_step80,g160=a2b-grpo/adapter_step160,g240=a2b-grpo/adapter_step240,g320=a2b-grpo/adapter_step320,g400=a2b-grpo/adapter_step400,g480=a2b-grpo/adapter_step480"
fi
until grep -q "$DONE" $V/logs/driver.log 2>/dev/null; do sleep 120; done
log "driver finished, selecting on val"
echo "$ARMS" | while IFS='|' read arm base vdir cands; do
  best=$($PY - "$V/val_out/$vdir" "$V/runs" "$cands" <<'PY'
import sys, json, os
d, runs, cands = sys.argv[1:4]; best = None
for kv in cands.split(","):
    n, rel = kv.split("=")
    try:
        s = (json.load(open(f"{d}/score_{n}_task.json"))["subset_avg"] + json.load(open(f"{d}/score_{n}_notask.json"))["subset_avg"]) / 2
    except Exception: continue
    if os.path.isdir(f"{runs}/{rel}") and (best is None or s > best[0]): best = (s, n, f"{runs}/{rel}")
print("%s|%s|%.4f" % (best[1], best[2], best[0]) if best else "")
PY
)
  [ -n "$best" ] || { log "$arm: no val scores"; continue; }
  name=${best%%|*}; rest=${best#*|}; path=${rest%%|*}; sc=${rest##*|}
  log "$arm: best on val = $name ($sc) -> test once"
  env W=$W BASE=$base bash $HOME/v3/bench_v3.sh "test-$arm-$name=$path" >> $L 2>&1
  log "$arm: test done (test-$arm-$name)"
done
log "autotest done"
