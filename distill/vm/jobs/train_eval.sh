#!/usr/bin/env bash
# Train LoRA runs one after another, then label the validation sets with every saved adapter
# (one vLLM server with multi-LoRA per size), then judge and score. Usage:
#   ROUND=main ORDER_END=12000 CKPTS="1000 2000 4000 8000 12000" \
#     bash distill/vm/jobs/train_eval.sh 4b "human cleaned" "0"
# A larger ORDER_END continues each run from its latest checkpoint (12k -> 24k): the learning rate is
# constant after warmup and rows are read in `order`, so this equals one longer run.
# STAGE=train or STAGE=eval runs only that half; default both.
# LIMIT=N labels only N val segments per model (smoke test).
# Resumable: the round folder is fetched first; a run without its `done` marker continues from its
# latest adapter_step* (every checkpoint saves the optimizer and RNG state), and val segments
# already labeled are skipped.
# Outputs: $W/<round>/<size>/<arm>_s<seed>/adapter_step*/ (+ trainer_state.pt),
#          $W/<round>/<size>/val/preds_<arm>_s<seed>_<samples>.jsonl, judged_*, score_*.
source "$(dirname "$0")/common.sh"
cd "$REPO"
SIZE=$1; ARMS=$2; SEEDS=$3
ROUND=${ROUND:-main}; ORDER_END=${ORDER_END:-12000}; CKPTS=${CKPTS:-"1000 2000 4000 8000 12000"}
case $SIZE in 4b) BASE=$STUDENT_4B; REV=$STUDENT_4B_REV ;; 8b) BASE=$STUDENT_8B; REV=$STUDENT_8B_REV ;; *) exit 1 ;; esac
BASE_DIR=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$BASE', revision='$REV'))")
sync_down data/final; sync_down labels
F=$W/data/final; FR=$W/data/frames; L=$W/labels
[ -d "$FR" ] || sync_down data/frames
R=$W/$ROUND/$SIZE
STAGE=${STAGE:-all}
sync_down $ROUND/$SIZE || true
mkdir -p $R/val

# 1. Train.
for ARM in $ARMS; do for SEED in $SEEDS; do
    [ "$STAGE" = eval ] && continue
    RUN=$R/${ARM}_s$SEED
    DONE=$RUN/done; [ "$ORDER_END" = 12000 ] || DONE=$RUN/done_$ORDER_END   # `done` marks the 12k run
    [ -f $DONE ] && continue
    RESUME=()
    # Latest checkpoint that has a trainer state: an evaluation checkpoint or the rolling resume one.
    BEST=$(for d in $RUN/adapter_step* $RUN/resume_step*; do
               [ -f "$d/trainer_state.pt" ] && echo "$(echo "$d" | sed 's/.*_step//') $d"
           done 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2 || true)
    if [ -n "$BEST" ]; then
        RESUME=(--resume-from $BEST); echo "TRAIN_EVAL|resuming $RUN from $(basename $BEST)"
    fi
    mkdir -p $RUN
    bg_sync_start $RUN 900
    vram_start $RUN.vram.txt
    TRAIN=$F/train_pool.jsonl; [ -s $TRAIN ] || TRAIN=$F/train.jsonl   # rows are kept by order below
    $PY distill/sft/train_lora.py --model-dir "$BASE_DIR" --arm $ARM --train $TRAIN \
        $([ -s $L/labels_cleaned.jsonl ] && echo --labels-cleaned $L/labels_cleaned.jsonl) \
        --order-start 0 --order-end $ORDER_END --frames-root $FR --out-dir $RUN \
        --warmup-steps 8 --checkpoint-samples $CKPTS --state-samples $CKPTS --resume-every-samples ${RESUME_EVERY:-1024} \
        --seed $SEED "${RESUME[@]}" 2>&1 | tee -a $RUN.log
    vram_stop
    bg_sync_stop
    # Done only when the last logged step is the run's final step and covers ORDER_END rows (less any
    # dropped segments); the .log alone also holds earlier, shorter runs.
    $PY -c "import json,sys; r=json.loads(open(sys.argv[1]).read().splitlines()[-1]); sys.exit(not (r['step'] == r['of'] and r['samples'] >= 0.95 * $ORDER_END))" \
        $RUN/train_log.jsonl && touch $DONE
    cp $RUN.log $RUN.vram.txt $RUN/ 2>/dev/null || true
    sync_up $RUN
    [ -f $DONE ] || { echo "TRAIN_EVAL|$RUN failed, see $RUN.log"; exit 1; }
done; done

[ "$STAGE" = train ] && { echo "TRAIN_EVAL|$ROUND $SIZE train done"; exit 0; }

# 2. Label val with every adapter (multi-LoRA), plus zero-shot once per round and size.
$PY distill/sft/build_eval_root.py --val $F/val_hdepic.jsonl $F/val_robointer.jsonl $F/val_galaxea.jsonl --out-root $W/eval_val
MODULES=()
for ARM in $ARMS; do for SEED in $SEEDS; do for N in $CKPTS; do
    STEP=$((N / 16)); A=$R/${ARM}_s$SEED/adapter_step$STEP
    [ -d $A ] && MODULES+=("${ARM}_s${SEED}_${N}=$A")
done; done; done
UTIL=$(mem_util 31000)
serve_start 8000 $R/val/server.log "$BASE_DIR" --served-model-name base --enable-lora --max-lora-rank 16 \
    --max-loras 4 --lora-modules "${MODULES[@]}" --gpu-memory-utilization "$UTIL" \
    --max-model-len 8192 --limit-mm-per-prompt '{"image": 5}'
PREDS=()
bg_sync_start $R/val 900
drop_http_failed $R/val/preds_base.jsonl
$PY -m benchmark.label --root $W/eval_val --frames-root $FR --model base --out $R/val/preds_base.jsonl ${LIMIT:+--limit $LIMIT}
PREDS+=($R/val/preds_base.jsonl)
for M in "${MODULES[@]}"; do
    name=${M%%=*}
    drop_http_failed $R/val/preds_$name.jsonl
    t0=$(date +%s)
    $PY -m benchmark.label --root $W/eval_val --frames-root $FR --model $name --out $R/val/preds_$name.jsonl ${LIMIT:+--limit $LIMIT}
    echo "TIMING|$name wall_s=$(( $(date +%s) - t0 ))" >>$R/val/timing.txt
    PREDS+=($R/val/preds_$name.jsonl)
done
bg_sync_stop
serve_stop 8000
sync_up $R/val

# 3. Judge and score.
bash distill/vm/jobs/judge.sh $W/eval_val "${PREDS[@]}"
for P in "${PREDS[@]}"; do
    name=$(basename $P .jsonl); name=${name#preds_}
    $PY distill/sft/score_by_bucket.py --root $W/eval_val --judged $R/val/judged_$name.jsonl --out $R/val/score_bucket_$name.json
done
sync_up $R
echo "TRAIN_EVAL|$ROUND $SIZE arms=[$ARMS] seeds=[$SEEDS] done"
