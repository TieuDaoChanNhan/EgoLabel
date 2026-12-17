#!/usr/bin/env bash
# Step 1: lerobot-annotate on WGO-Bench + the same VLM per gold segment (benchmark protocol), one GPU.
#   SMOKE=1 bash gpu_1_annotate.sh      # 1 episode per dataset + 20 segments, to check the server first
#   bash gpu_1_annotate.sh              # full run (resumable)
# Detach the full run:  setsid nohup bash gpu_1_annotate.sh > $LOGS/gpu_1.log 2>&1 &
# LABELER=full (default, >= 70 GB GPU); LABELER=awq is 4-bit, for checks only (common.sh). Other knobs: GPU,
# GPU_UTIL (share of the WHOLE GPU; on a shared GPU the check prints one that fits), MAXLEN, SEQS.
# CLEAN=1 deletes the labeler weights afterwards (re-downloadable).
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"
SMOKE=${SMOKE:-0}; CLEAN=${CLEAN:-0}
LOG=$LOGS/vllm_labeler_$LABELER_TAG.log

need_gpu "$LABELER_GB" "$LABELER_UTIL" || exit 1
fetch "$LABELER_REPO" "$LABELER_REV" > /dev/null || { echo "FETCH|failed"; exit 1; }
serve "$LABELER_REPO" "$LABELER_NAME" 8000 "$LOG" --revision "$LABELER_REV" --max-model-len "$LABELER_MAXLEN" \
  --max-num-seqs "$LABELER_SEQS" --gpu-memory-utilization "$LABELER_UTIL" --limit-mm-per-prompt '{"image": 8}' || exit 1
trap 'stop_serve "$LOG"' EXIT

ANN=$EXT/lerobot_wgo_annotated_$LABELER_TAG; OUTN=lerobot_annotate_$LABELER_TAG; BASE=zs_$LABELER_TAG; ONLY=(); LIMIT=()
if [ "$SMOKE" = 1 ]; then ANN=$EXT/smoke/lerobot_wgo_annotated_$LABELER_TAG; OUTN=smoke/$OUTN; BASE=smoke/$BASE
  ONLY=(--only_episodes='[0]'); LIMIT=(--limit 20); fi
mkdir -p "$ANN" "$RUNS/$OUTN" "$RUNS/$BASE"
annotate_flags http://127.0.0.1:8000/v1 "$LABELER_NAME" "$LABELER_SEQS"

# (a) lerobot-annotate rewrites datasets in place, so it works on a copy of the converted ones.
for src in "$LR"/wgo-*; do
  d=$ANN/$(basename "$src")
  [ -f "$d/.annotate_done" ] && continue
  rm -rf "$d"; cp -r "$src" "$d"
  echo "ANNOTATE|$(basename "$d") $(date +%T)"
  "$(dirname "$PY")/lerobot-annotate" --root="$d" "${ONLY[@]}" "${ANN_FLAGS[@]}" \
    > "$LOGS/annotate_${LABELER_TAG}_$(basename "$d").log" 2>&1 \
    && touch "$d/.annotate_done" || { echo "ANNOTATE|failed, see $LOGS/annotate_${LABELER_TAG}_$(basename "$d").log"; tail -5 "$LOGS/annotate_${LABELER_TAG}_$(basename "$d").log"; }
done
"$PY" "$OUT_DIR/lerobot_readback.py" --root "$WGO" --annotated "$ANN" --out "$RUNS/$OUTN/preds.jsonl" | tail -30

# (b) Same VLM, same server, the benchmark's per-segment protocol (5 frames of the gold segment + task).
#     label_av1.py = benchmark.label + a PyAV reader for the AV1 galaxea videos, which common
#     OpenCV builds cannot decode (without it all 123 galaxea segments get no frames).
( cd "$EGO" && PYTHONPATH="$EGO" "$PY" "$OUT_DIR/label_av1.py" --root "$WGO" --out "$RUNS/$BASE/preds.jsonl" \
    --base-url http://127.0.0.1:8000/v1 --model "$LABELER_NAME" --workers "$LABELER_SEQS" "${LIMIT[@]}" )

grep -h -E 'max_model_len|context length|out of memory|OOM' "$LOG" | tail -3
stop_serve "$LOG"; trap - EXIT
[ "$CLEAN" = 1 ] && [ "$SMOKE" != 1 ] && drop_model "$LABELER_REPO"
echo "GPU_1|done $(date +%T). Next: bash gpu_2_flora.sh full, then bash gpu_3_judge.sh"
