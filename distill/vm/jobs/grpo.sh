#!/usr/bin/env bash
# GRPO pilot on top of the 4B cleaned adapter at 12k samples. Stages (STAGE=check|train|eval|test|all):
#   check  the reward judge (Qwen3.5-4B) re-judges validation pairs already judged by the 32B judge;
#          it must pass the fixed thresholds (false accept <= 10%, kappa >= 0.70) before training
#   train  GRPO on training segments 12k-24k (unseen by the 12k adapter), reward = reward judge vs
#          the teacher-cleaned label; checkpoints at SAVE steps
#   eval   label the validation sets with every checkpoint (plus the starting adapter, reused), judge
#          with the 32B judge against the original labels and against the teacher-cleaned labels
#   test   one-time WGO-Bench test of one checkpoint, chosen on validation by a rule fixed in advance:
#          the highest average over sources against the original references; checkpoints within
#          0.5 points of it are separated by the average against the cleaned references. Paired
#          comparisons against the starting adapter, zero-shot and the other GRPO run
#   bash distill/vm/jobs/grpo.sh                 # all stages
#   DYN=1 bash distill/vm/jobs/grpo.sh           # dynamic sampling (skip segments without a signal)
#   SMOKE=1 bash distill/vm/jobs/grpo.sh         # 3 steps, 20 segments per evaluation
# Resumable: training continues from its latest checkpoint; labeled segments and judge verdicts are reused.
# Outputs: $W/grpo/4b/{check_judge.json, <run>/, val/, val_cleaned/, test_wgo/}
source "$(dirname "$0")/common.sh"
cd "$REPO"
STAGE=${STAGE:-all}
STEPS=${STEPS:-240}; SAVE=${SAVE:-"80 160 240"}; P=${P:-4}; G=${G:-8}; LR=${LR:-1e-5}; SEED=${SEED:-0}
RUN=cleaned12k_s$SEED; GR=$W/grpo/4b; MUST_PASS=1; DYN_ARG=(); OTHER=""
# Dynamic sampling is its own run; its test also compares it with the run without it.
[ "${DYN:-0}" = 1 ] && { RUN=cleaned12k_ds_s$SEED; DYN_ARG=(--dynamic); OTHER=grpo_cleaned12k_s${SEED}_240; }
# The smoke test writes to its own folder, so it never mixes with the real run.
if [ "${SMOKE:-0}" = 1 ]; then STEPS=3; SAVE=3; RUN=smoke; LIMIT=20; GR=$W/grpo/smoke; MUST_PASS=0; fi
INIT_NAME=cleaned_s0_12000
OUT=$GR/$RUN; mkdir -p $GR
BASE_DIR=$($PY -c "from huggingface_hub import snapshot_download; print(snapshot_download('$STUDENT_4B', revision='$STUDENT_4B_REV'))")
trap 'serve_stop 8010; serve_stop 8000; bg_sync_stop; vram_stop' EXIT

sync_down data/final; sync_down labels
F=$W/data/final; FR=$W/data/frames; L=$W/labels
sync_down main/4b/cleaned_s0/adapter_step750 || true
INIT=$W/main/4b/cleaned_s0/adapter_step750
[ -f $INIT/adapter_config.json ] || { echo "GRPO|missing starting adapter $INIT"; exit 1; }
sync_down ${GR#$W/} || true

reward_judge_start() {
    serve_start 8010 $W/logs/reward_judge.log "$REWARD_JUDGE" --revision "$REWARD_JUDGE_REV" \
        --gpu-memory-utilization "$(mem_util 16000)" --max-model-len 4096 --max-num-seqs 64
}

# Validation roots: original references, and the teacher-cleaned references.
$PY distill/sft/build_eval_root.py --val $F/val_hdepic.jsonl $F/val_robointer.jsonl $F/val_galaxea.jsonl --out-root $W/eval_val
sync_down teacher/qwen36 || true
$PY distill/rl/cleaned_val_root.py --root $W/eval_val --labels $W/teacher/qwen36/val_preds_cleaned.jsonl \
    --out-root $W/eval_val_cleaned

# 1. Check the reward judge.
if [ "$STAGE" = all ] || [ "$STAGE" = check ]; then
    if [ ! -s $GR/check_judge.json ]; then
        sync_down main/4b/val || true
        reward_judge_start
        $PY distill/rl/check_judge.py --root $W/eval_val --judged $W/main/4b/val/judged_*.jsonl \
            --base-url http://127.0.0.1:8010/v1 --model "$REWARD_JUDGE" --sample ${LIMIT:-4000} \
            --out $GR/check_judge.json || true
        serve_stop 8010
        sync_up $GR   # the store uploads folders; only check_judge.json is new at this point
    fi
    cat $GR/check_judge.json
    if ! $PY -c "import json,sys; sys.exit(0 if json.load(open('$GR/check_judge.json'))['pass'] else 2)"; then
        if [ $MUST_PASS = 1 ]; then echo "GRPO|reward judge failed the check; not training"; exit 2; fi
        echo "GRPO|reward judge check not passed (ignored in the smoke test: too few pairs)"
    fi
fi

# 2. Train.
if [ "$STAGE" = all ] || [ "$STAGE" = train ]; then
    if [ ! -f $OUT/done ]; then
        [ -d "$FR" ] || sync_down data/frames
        TRAIN=$F/train_pool.jsonl; [ -s $TRAIN ] || TRAIN=$F/train.jsonl
        RESUME=()
        BEST=$(for d in $OUT/adapter_step* $OUT/resume_step*; do
                   [ -f "$d/trainer_state.pt" ] && echo "$(echo "$d" | sed 's/.*_step//') $d"
               done 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2 || true)
        [ -n "$BEST" ] && { RESUME=(--resume_from $BEST); echo "GRPO|resuming from $(basename $BEST)"; }
        mkdir -p $OUT
        reward_judge_start
        bg_sync_start $OUT 900
        vram_start $OUT/vram.txt
        $PY distill/rl/grpo.py --model_dir "$BASE_DIR" --sft_adapter $INIT --train $TRAIN \
            --labels $L/labels_cleaned.jsonl --order_start 12000 --order_end 24000 --frames_root $FR \
            --out_dir $OUT --judge_url http://127.0.0.1:8010/v1 --judge_model "$REWARD_JUDGE" \
            --steps $STEPS --save_steps "${SAVE// /,}" --segments_per_step $P --group $G --lr $LR --seed $SEED \
            "${DYN_ARG[@]}" "${RESUME[@]}" 2>&1 | tee -a $OUT/run.log
        vram_stop; bg_sync_stop; serve_stop 8010
        [ -f $OUT/adapter_step$STEPS/adapter_config.json ] && touch $OUT/done
        sync_up $OUT
        [ -f $OUT/done ] || { echo "GRPO|training did not finish, see $OUT/run.log"; exit 1; }
    fi
fi

MODULES=("$INIT_NAME=$INIT")
for s in $SAVE; do
    [ -f $OUT/adapter_step$s/adapter_config.json ] && MODULES+=("grpo_${RUN}_$s=$OUT/adapter_step$s")
done
serve_student() {   # <log>
    serve_start 8000 $1 "$BASE_DIR" --served-model-name base --enable-lora --max-lora-rank 16 \
        --max-loras 4 --lora-modules "${MODULES[@]}" --gpu-memory-utilization "$(mem_util 31000)" \
        --max-model-len 8192 --limit-mm-per-prompt '{"image": 5}'
}

# 3. Validation: label once, judge against both references.
if [ "$STAGE" = all ] || [ "$STAGE" = eval ]; then
    [ -d "$FR" ] || sync_down data/frames
    V=$GR/val; VC=$GR/val_cleaned; mkdir -p $V $VC
    sync_down main/4b/val || true
    # The starting adapter's validation labels already exist; reuse them (same server and prompt).
    [ -s $V/preds_$INIT_NAME.jsonl ] || cp $W/main/4b/val/preds_$INIT_NAME.jsonl $V/ 2>/dev/null || true
    serve_student $V/server.log
    PREDS=()
    for M in "${MODULES[@]}"; do
        name=${M%%=*}
        drop_http_failed $V/preds_$name.jsonl
        $PY -m benchmark.label --root $W/eval_val --frames-root $FR --model $name --out $V/preds_$name.jsonl ${LIMIT:+--limit $LIMIT}
        PREDS+=($V/preds_$name.jsonl)
    done
    serve_stop 8000
    PREDS_C=()
    for P_ in "${PREDS[@]}"; do cp $P_ $VC/; PREDS_C+=($VC/$(basename $P_)); done
    bash distill/vm/jobs/judge.sh $W/eval_val "${PREDS[@]}"
    bash distill/vm/jobs/judge.sh $W/eval_val_cleaned "${PREDS_C[@]}"
    sync_up $V; sync_up $VC
fi

# 4. One-time WGO-Bench test of the checkpoint chosen on validation.
if [ "$STAGE" = all ] || [ "$STAGE" = test ]; then
    WGO=$W/data/wgo
    [ -s $WGO/segments.jsonl ] || $PY -m benchmark.wgo_prepare --root $WGO
    T=$GR/test_wgo; mkdir -p $T
    sync_down main/4b/test_wgo || true
    for n in base $INIT_NAME; do
        for k in preds judged; do [ -s $T/${k}_$n.jsonl ] || cp $W/main/4b/test_wgo/${k}_$n.jsonl $T/; done
    done
    SEL=$($PY distill/rl/pick_checkpoint.py --gr $GR --run $RUN --steps $SAVE) || exit 1
    echo "GRPO|checkpoint chosen on validation: step $SEL"; echo $SEL > $T/selected_$RUN.txt
    FINAL=grpo_${RUN}_$SEL
    [ -f $OUT/adapter_step$SEL/adapter_config.json ] || { echo "GRPO|missing adapter step $SEL"; exit 1; }
    MODULES=("$FINAL=$OUT/adapter_step$SEL")
    serve_student $T/server.log
    drop_http_failed $T/preds_$FINAL.jsonl
    $PY -m benchmark.label --root $WGO --model $FINAL --out $T/preds_$FINAL.jsonl ${LIMIT:+--limit $LIMIT}
    serve_stop 8000
    bash distill/vm/jobs/judge.sh $WGO $T/preds_$FINAL.jsonl
    for b in $INIT_NAME base $OTHER; do
        [ -s $T/judged_$b.jsonl ] || continue
        $PY -m benchmark.compare --root $WGO --a $T/judged_$FINAL.jsonl --b $T/judged_$b.jsonl --out $T/compare_${FINAL}_vs_$b.json
    done
    sync_up $T
fi
echo "GRPO|$RUN stage=$STAGE done"
