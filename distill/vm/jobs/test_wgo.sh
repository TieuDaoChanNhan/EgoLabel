#!/usr/bin/env bash
# One-time test on WGO-Bench (all subsets) with the final adapters, fixed in advance (the last
# checkpoint of each run), plus the zero-shot base model. Label, judge, score, paired comparisons.
#   ROUND=main bash distill/vm/jobs/test_wgo.sh 4b "human cleaned" 0
# Resumable: segments already labeled and verdicts already in the judge cache are skipped.
# Outputs: $W/<round>/<size>/test_wgo/preds_<name>.jsonl, judged_<name>.jsonl, score_<name>.json,
#          compare_<a>_vs_<b>.json, timing.txt.
source "$(dirname "$0")/common.sh"
cd "$REPO"
SIZE=$1; ARMS=$2; SEEDS=$3
ROUND=${ROUND:-main}; FINAL=${FINAL:-12000}
case $SIZE in 4b) BASE=$STUDENT_4B; REV=$STUDENT_4B_REV ;; 8b) BASE=$STUDENT_8B; REV=$STUDENT_8B_REV ;; *) exit 1 ;; esac
BASE_DIR=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$BASE', revision='$REV'))")
WGO=$W/data/wgo
[ -s $WGO/segments.jsonl ] || $PY -m benchmark.wgo_prepare --root $WGO
R=$W/$ROUND/$SIZE; T=$R/test_wgo
sync_down $ROUND/$SIZE/test_wgo || true
mkdir -p $T

STEP=$((FINAL / 16)); MODULES=()
for ARM in $ARMS; do for SEED in $SEEDS; do
    A=$R/${ARM}_s$SEED/adapter_step$STEP
    [ -d $A ] || sync_down $ROUND/$SIZE/${ARM}_s$SEED/adapter_step$STEP || true
    if [ ! -f $A/adapter_config.json ]; then   # a few dropped segments make the last step slightly earlier
        sync_down $ROUND/$SIZE/${ARM}_s$SEED || true
        A=$(for d in $R/${ARM}_s$SEED/adapter_step*; do echo "$(echo $d | sed 's/.*_step//') $d"; done 2>/dev/null \
            | sort -n | awk -v s=$STEP '$1 <= s && $1 > s * 0.95 {p=$2} END {print p}')
    fi
    [ -n "$A" ] && [ -f $A/adapter_config.json ] || { echo "TEST_WGO|missing final adapter for ${ARM}_s$SEED"; exit 1; }
    echo "TEST_WGO|${ARM}_s$SEED final adapter: $A"
    MODULES+=("${ARM}_s${SEED}_${FINAL}=$A")
done; done

UTIL=$(mem_util 31000)
serve_start 8000 $T/server.log "$BASE_DIR" --served-model-name base --enable-lora --max-lora-rank 16 \
    --max-loras 4 --lora-modules "${MODULES[@]}" --gpu-memory-utilization "$UTIL" \
    --max-model-len 8192 --limit-mm-per-prompt '{"image": 5}'
PREDS=()
for name in base "${MODULES[@]%%=*}"; do
    drop_http_failed $T/preds_$name.jsonl
    t0=$(date +%s)
    $PY -m benchmark.label --root $WGO --model $name --out $T/preds_$name.jsonl ${LIMIT:+--limit $LIMIT}
    echo "TIMING|$name wall_s=$(( $(date +%s) - t0 ))" >>$T/timing.txt
    PREDS+=($T/preds_$name.jsonl)
done
serve_stop 8000
sync_up $T

bash distill/vm/jobs/judge.sh $WGO "${PREDS[@]}"

# Paired comparisons (episode bootstrap): every pair of arms, and every arm against zero-shot.
NAMES=("${MODULES[@]%%=*}")
for ((i = 0; i < ${#NAMES[@]}; i++)); do
    a=${NAMES[$i]}
    $PY -m benchmark.compare --root $WGO --a $T/judged_$a.jsonl --b $T/judged_base.jsonl --out $T/compare_${a}_vs_base.json
    for ((j = i + 1; j < ${#NAMES[@]}; j++)); do
        b=${NAMES[$j]}
        $PY -m benchmark.compare --root $WGO --a $T/judged_$a.jsonl --b $T/judged_$b.jsonl --out $T/compare_${a}_vs_$b.json
    done
done
sync_up $T
echo "TEST_WGO|$ROUND $SIZE arms=[$ARMS] seeds=[$SEEDS] done"
