#!/usr/bin/env bash
# Step 3 (one GPU, 24 GB is enough): judge every new run with the benchmark's open judge, then the report.
#   bash gpu_3_judge.sh          # judges whatever preds exist (resumable via the judge cache)
# Judge = Qwen/Qwen3-32B-AWQ at the benchmark's revision, text only, 4096 context (benchmark/README.md).
# It first re-judges the committed zeroshot-v1 Qwen3.6-27B labels, so the report states how well this
# judge agrees with the committed verdicts before any new number is read.
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"
CLEAN=${CLEAN:-0}; GPU_UTIL=${GPU_UTIL:-0.90}   # share of the whole GPU; lower it on a shared GPU
LOG=$LOGS/vllm_judge.log

need_gpu 22 "$GPU_UTIL" || exit 1
fetch "$JUDGE_REPO" "$JUDGE_REV" > /dev/null || { echo "FETCH|failed"; exit 1; }
serve "$JUDGE_REPO" "$JUDGE_NAME" 8001 "$LOG" --revision "$JUDGE_REV" --max-model-len 4096 --max-num-seqs 64 \
  --gpu-memory-utilization "$GPU_UTIL" || exit 1
trap 'stop_serve "$LOG"' EXIT

judge() {  # judge <preds.jsonl> <judged.jsonl>
  ( cd "$EGO" && "$PY" -m benchmark.judge --preds "$1" --root "$WGO" --out "$2" \
      --base-url http://127.0.0.1:8001/v1 --model "$JUDGE_NAME" --cache "$RUNS/judge_cache.jsonl" --workers 16 ) | tail -2
}
mkdir -p "$RUNS/calib"
judge "$EGO/benchmark/results/zeroshot-v1/zs-qwen36-27b/preds.jsonl" "$RUNS/calib/judged_zeroshot-v1_qwen36.jsonl"
for dir in "$RUNS"/lerobot_annotate_* "$RUNS"/zs_* "$RUNS"/flora_native_*; do
  name=$(basename "$dir")
  [ -f "$RUNS/$name/preds.jsonl" ] || continue
  echo "JUDGE|$name"
  judge "$RUNS/$name/preds.jsonl" "$RUNS/$name/judged.jsonl"
done
stop_serve "$LOG"; trap - EXIT
[ "$CLEAN" = 1 ] && drop_model "$JUDGE_REPO"
"$PY" "$OUT_DIR/report.py"
echo "GPU_3|done $(date +%T). Report: $RUNS/REPORT.md"
