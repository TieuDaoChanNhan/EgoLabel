#!/usr/bin/env bash
# distill-v3: one job on a GCP VM. Runs as the VM's startup script at every boot, so a spot VM that was
# stopped (preempted) continues the same job when it is started again. Settings come from the VM's
# metadata (set by launch.sh). Everything is read from and written to the bucket; the VM shuts down at
# the end. Jobs:
#   setup        install the environment only (to bake an image)
#   teacher      hosted Neon labels:        ROWS=sft|grpo START END NAME SPEND_CAP [WORKERS]
#   sft          one SFT run:                RUN ARM SEED ORDER_END CKPTS LABELS [VISION=1] [DROPOUT=1]
#                                            [TRAIN=<split name>] [INIT=<bucket dir of a checkpoint with state>]
#                                            [DPCHECK=1: data-parallel check before the first start]
#                                            [STUDENT=repo@rev] [GPR=<GPUs per model copy>]
#   check        reward-judge check (inputs: checks/reward_judge/check_inputs.tar.gz)
#   eval27       val of CANDS, then EgoLabel-Bench once for the best: RUN CANDS BENCH MD5_wgo MD5_fineart100 [STUDENT] [FORCE_MERGE=1]
#   grpo         one GRPO run (>= 2 GPUs):   RUN ARM SEED INIT [DS=1] [STEPS=480] [SAVE=80,160,...] [GEN_BATCH=1]
#                                            [GRPO_LABELS=<bucket path of the reward labels>]
#                policy on every GPU but the last (data parallel), reward judge (Qwen3.5-4B) on the last GPU;
#                reward reference = the arm's own label
# sft and grpo use every GPU of the VM (torchrun, data parallel; same update as on one GPU).
# Outputs: $B/labels/<NAME>/, $B/runs/<RUN>/; a DONE marker in that folder stops any rerun.
set -uo pipefail
md() { curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" || true; }
JOB=$(md JOB); B=$(md BUCKET); W=/opt/v3
export HOME=/root HF_HOME=$W/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p $W/logs; exec >>$W/logs/job.log 2>&1
log() { echo "V3|$(date -u +%FT%TZ)|$*"; }
done_marker() { echo "$B/$1/DONE"; }
finish() { log "finish $1"; local t=$(date -u +%s); gcloud storage cp $W/logs/job.log "$B/logs/$(hostname)-$t.log" >/dev/null 2>&1
    gcloud storage cp $W/logs/*.log $W/eval/*/*.log "$B/logs/$(hostname)-$t/" >/dev/null 2>&1; [ "$(md KEEP)" = 1 ] || shutdown -h now; exit 0; }

setup_env() {
    [ -f $W/.env_ok ] && return 0
    apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv python3-pip git tmux >/dev/null
    python3 -m venv $W/.boot && $W/.boot/bin/pip install -q -U pip uv
    $W/.boot/bin/uv venv -q --seed --python 3.12 $W/.venv
    $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python "vllm==0.34.0" --torch-backend=auto
    $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python "transformers==5.22.2" "peft==0.22.0" \
        "accelerate==1.16.0" requests numpy pillow opencv-python-headless pytest huggingface_hub
    $W/.venv/bin/python -c "import torch, vllm, peft; print('V3|env torch', torch.__version__, 'vllm', vllm.__version__, 'peft', peft.__version__, 'cuda', torch.cuda.is_available())"
    touch $W/.env_ok
}
fetch_repo() {   # the committed code of this run, put in the bucket by launch.sh
    rm -rf $W/repo && mkdir -p $W/repo
    gcloud storage cp "$B/code/$(md CODE)" $W/repo.tar.gz >/dev/null && tar xzf $W/repo.tar.gz -C $W/repo         || finish "cannot fetch code $(md CODE)"
    log "code $(md CODE)"
}
fetch_data() {   # split files, and the frames (tar shards) unpacked to $W/frames
    mkdir -p $W/data $W/frames
    gcloud storage rsync -r "$B/data/split" $W/data/split >/dev/null || finish "cannot fetch data"
    # Shards are fetched again when the bucket has new ones (rsync only copies what is missing).
    gcloud storage rsync -r "$B/data/frames_shards" $W/frames_shards >/dev/null || finish "cannot fetch frames"
    for t in $W/frames_shards/*/*.tar; do
        [ -f "$t.x" ] && continue
        tar xf "$t" -C $W/frames && : > "$t.x"
    done
    N=$(find $W/frames -name 4.jpg | wc -l); log "data $N segments with frames"
    [ "$N" -gt 0 ] || finish "no frames"
}
NG=$(nvidia-smi -L 2>/dev/null | wc -l); [ "$NG" -gt 0 ] || NG=1; LAST=$((NG - 1))
POL=$(seq -s, 0 $((NG > 1 ? NG - 2 : 0)))   # policy GPUs when the last one serves the judge
TR="$W/.venv/bin/torchrun --standalone"
latest_state() {   # newest adapter_step*/resume_step* dir in $1 that has trainer_state.pt
    ls -d $1/adapter_step* $1/resume_step* 2>/dev/null | while read d; do
        [ -f $d/trainer_state.pt ] && echo "${d##*_step} $d"; done | sort -n | tail -1 | cut -d' ' -f2
}
model_4b() {   # the student: metadata STUDENT=repo@revision, Qwen3-VL-4B by default
    local m=$(md STUDENT); m=${m:-Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17}
    $W/.venv/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('${m%@*}', revision='${m#*@}'))"; }

case $JOB in
setup)
    setup_env; model_4b >/dev/null; finish setup ;;

teacher)   # CPU VM; the hosted teacher is called with the VM's service account
    NAME=$(md NAME); OUT=labels/$NAME
    gcloud storage ls "$(done_marker $OUT)" >/dev/null 2>&1 && finish "already done"
    $W/.venv/bin/python -c "import requests" 2>/dev/null || {
        apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv >/dev/null
        rm -rf $W/.venv; python3 -m venv $W/.venv && $W/.venv/bin/pip install -q requests; }
    $W/.venv/bin/python -c "import requests" || finish "no python env"
    fetch_repo; fetch_data
    mkdir -p $W/$OUT; gcloud storage rsync -r "$B/$OUT" $W/$OUT >/dev/null 2>&1 || true
    cd $W/repo
    ( while true; do sleep 300; gcloud storage rsync -r $W/$OUT "$B/$OUT" >/dev/null 2>&1; done ) & SYNC=$!
    $W/.venv/bin/python distill/teacher/rewrite_labels.py --rows $W/data/split/$(md ROWS).jsonl \
        --order-start $(md START) --order-end $(md END) --frames-root $W/frames --out $W/$OUT/labels.jsonl \
        --hosted --model google/gemini-4-neon --teacher neon-medium --effort medium \
        --spend-cap $(md SPEND_CAP) --workers $(n=$(md WORKERS); echo ${n:-16})
    RC=$?; kill $SYNC
    gcloud storage rsync -r $W/$OUT "$B/$OUT" >/dev/null
    [ $RC = 0 ] && echo ok | gcloud storage cp - "$(done_marker $OUT)" >/dev/null
    finish "teacher rc=$RC" ;;

sft)
    RUN=$(md RUN); OUT=runs/$RUN
    gcloud storage ls "$(done_marker $OUT)" >/dev/null 2>&1 && finish "already done"
    setup_env; fetch_repo; fetch_data
    LABELS=$(md LABELS); mkdir -p $W/labels/$LABELS $W/$OUT
    gcloud storage cp "$B/labels/$LABELS/labels.jsonl" $W/labels/$LABELS/ >/dev/null
    gcloud storage rsync -r "$B/$OUT" $W/$OUT >/dev/null 2>&1 || true
    RESUME=$(latest_state $W/$OUT)
    INIT=$(md INIT)
    if [ -z "$RESUME" ] && [ -n "$INIT" ]; then   # first start of a continued run (control): the given checkpoint
        mkdir -p $W/init && gcloud storage rsync -r "$B/$INIT" $W/init >/dev/null || finish "cannot fetch $INIT"
        RESUME=$W/init; RESEED=--reseed
    fi
    BASE=$(model_4b); cd $W/repo
    if [ "$(md DPCHECK)" = 1 ] && [ -z "$RESUME" ] && [ ! -f $W/$OUT/dp_check/dp_check.json ]; then
        # data-parallel check before the first start: 2 steps on 1 GPU vs all GPUs must agree
        bash distill/v3/smoke/dp_check.sh "$BASE" $W/data/split/sft.jsonl $W/labels/$LABELS/labels.jsonl $W/frames $W/$OUT/dp_check
        gcloud storage rsync -r -x '.*adapter_model.*|.*trainer_state.*' $W/$OUT/dp_check "$B/$OUT/dp_check" >/dev/null
        grep -q '"ok": true' $W/$OUT/dp_check/dp_check.json 2>/dev/null || finish "sft: data-parallel check FAILED"
        log "dp check ok $(tr -d '
 ' < $W/$OUT/dp_check/dp_check.json | cut -c1-300)"
        rm -rf $W/$OUT/dp_check/one $W/$OUT/dp_check/multi
    fi
    ( while true; do sleep 600; gcloud storage rsync -r $W/$OUT "$B/$OUT" >/dev/null 2>&1; done ) & SYNC=$!
    ( while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >> $W/$OUT/vram.txt; sleep 10; done ) & VRAM=$!
    if [ -n "$(md STUDENT)" ]; then   # Qwen3.5-family students: fast Gated DeltaNet kernels instead of the PyTorch fallback
        $W/.venv/bin/python -c "import fla" 2>/dev/null || $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python flash-linear-attention
        $W/.venv/bin/python -c "import causal_conv1d" 2>/dev/null || timeout 1800 $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python causal-conv1d > $W/logs/causal_conv1d.log 2>&1 || log "causal-conv1d not installed"
        $W/.venv/bin/python -c "import fla; print('V3|fla ok')" || log "fla missing"
    fi
    GPR=$(md GPR); GPR=${GPR:-1}; export EGOLABEL_GPUS_PER_RANK=$GPR   # GPR>1: one model copy over GPR GPUs (27B)
    $TR --nproc_per_node $((NG / GPR)) distill/sft/train_lora.py --model-dir "$BASE" --arm $(md ARM) --train $W/data/split/$(n=$(md TRAIN); echo ${n:-sft}).jsonl \
        --labels-cleaned $W/labels/$LABELS/labels.jsonl --order-start 0 --order-end $(md ORDER_END) \
        --frames-root $W/frames --out-dir $W/$OUT --warmup-steps 8 --checkpoint-samples $(md CKPTS) \
        --state-samples $(md CKPTS) --resume-every-samples 512 --seed $(md SEED) --vram-budget-mib 39000 \
        $([ "$(md DROPOUT)" = 0 ] || echo --task-dropout) $([ "$(md VISION)" = 1 ] && echo --vision-lora) \
        ${RESUME:+--resume-from $RESUME} ${RESEED:-} 2>&1 | tee -a $W/$OUT/train.log
    RC=${PIPESTATUS[0]}; kill $SYNC $VRAM
    gcloud storage rsync -r $W/$OUT "$B/$OUT" >/dev/null
    [ $RC = 0 ] && echo ok | gcloud storage cp - "$(done_marker $OUT)" >/dev/null
    finish "sft rc=$RC" ;;

eval27)    # 27B student: val of its SFT checkpoints, then EgoLabel-Bench once for the best on val.
           # RUN STUDENT CANDS="name=adapter_stepN ..." BENCH=<bucket path of the benchmark package> MD5_wgo MD5_fineart100
    RUN=$(md RUN); E=$W/eval/$RUN; mkdir -p $E
    gcloud storage ls "$B/runs/$RUN/eval/DONE" >/dev/null 2>&1 && finish "already done"
    setup_env; fetch_repo
    $W/.venv/bin/python -c "import fla" 2>/dev/null || $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python flash-linear-attention
    $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python av pandas pyarrow
    export FORCE_MERGE=$(md FORCE_MERGE)   # 1: merge each adapter into the base instead of serving it as LoRA
    BASE=$(model_4b); PY=$W/.venv/bin/python; HF=$W/.venv/bin/hf; export SERVE_ARGS="--tensor-parallel-size $NG --disable-custom-all-reduce"   # custom all-reduce fails on the A100 VMs (CUDA invalid argument)
    mkdir -p $W/models
    $HF download TieuDaoChanNhan/egolabel-val --repo-type dataset --local-dir $W/val_root >/dev/null 2>&1 || finish "cannot fetch val"
    [ -d $W/val_root/frames/hdepic ] || { mkdir -p $W/val_root/frames && tar xf $W/val_root/frames.tar -C $W/val_root/frames; } || finish "cannot unpack val frames"
    ln -sfn $W/val_root $W/eval_val; ln -sfn $W/val_root/frames $W/val_frames
    [ "$(find $W/val_root/frames -name 4.jpg | wc -l)" -ge 1600 ] || finish "val frames missing"
    $HF download Qwen/Qwen3-32B-AWQ --revision 0499c3ac83fdef8810b907a23894ba91e95eddd8 --local-dir $W/models/judge >/dev/null 2>&1 || finish "cannot fetch judge"
    CANDS=(); for kv in $(md CANDS); do n=${kv%%=*}; d=${kv#*=}
        mkdir -p $W/adapters/$n && gcloud storage rsync -r -x '.*trainer_state.*|.*optimizer.*' "$B/runs/$RUN/$d" $W/adapters/$n >/dev/null || finish "cannot fetch $d"
        CANDS+=("$n=$W/adapters/$n"); done
    cd $W/repo; export PYTHONPATH=$W/repo
    V=$W REPO=$W/repo PY=$PY VLLM=$W/.venv/bin/vllm BASE=$BASE JUDGE=$W/models/judge bash distill/v3/val_eval.sh $E/val "${CANDS[@]}" > $E/val.log 2>&1 || finish "val failed"
    gcloud storage rsync -r $E "$B/runs/$RUN/eval" >/dev/null 2>&1
    BEST=$($PY - $E/val $(for c in "${CANDS[@]}"; do echo ${c%%=*}; done) 2>> $E/val_summary.txt <<'PY'
import json, sys
d, names = sys.argv[1], sys.argv[2:]
sc = {n: (json.load(open(f"{d}/score_{n}_task.json"))["subset_avg"] + json.load(open(f"{d}/score_{n}_notask.json"))["subset_avg"]) / 2 for n in names}
for n in names: print(f"VAL {n} {sc[n] * 100:.2f}", file=sys.stderr)
print(max(names, key=sc.get))
PY
) || finish "no val scores"
    log "val: $(tr '\n' ' ' < $E/val_summary.txt) -> best $BEST"
    # EgoLabel-Bench once, with the benchmark package and settings used for every other labeler
    P=$W/bench; mkdir -p $P && gcloud storage cp "$(md BENCH)" $P/pkg.tar >/dev/null && tar xf $P/pkg.tar -C $P || finish "no benchmark package"
    cd $P
    [ -f $P/data/wgo/segments.jsonl ] || $PY -m benchmark.wgo_prepare --root $P/data/wgo > $E/prepare.log 2>&1
    [ -f $P/data/fineart100/segments.jsonl ] || $PY -m benchmark.fineart_prepare --root $P/data/fineart100 >> $E/prepare.log 2>&1
    for ts in wgo fineart100; do [ "$(md5sum $P/data/$ts/segments.jsonl | cut -d' ' -f1)" = "$(md MD5_$ts)" ] || finish "$ts test data differ"; done
    T=$E/test/test-27b-$BEST
    if [ "$FORCE_MERGE" = 1 ]; then   # serve the best adapter merged into the base, under the name $BEST
        [ -f $W/merged_best/merged_from.json ] || $PY $W/repo/distill/v3/merge_adapter.py --base $BASE --adapter $W/adapters/$BEST --out $W/merged_best > $E/merge_best.log 2>&1 || finish "merge failed"
        SRV=($W/merged_best --served-model-name $BEST)
    else SRV=($BASE --served-model-name base --enable-lora --max-lora-rank 16 --lora-modules "$BEST=$W/adapters/$BEST"); fi
    $W/.venv/bin/vllm serve "${SRV[@]}" \
        --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.90 --max-model-len 16384 --limit-mm-per-prompt '{"image": 8}' \
        --max-num-seqs 16 $SERVE_ARGS > $E/test_serve.log 2>&1 & SP=$!
    until curl -sf localhost:8000/v1/models >/dev/null; do kill -0 $SP 2>/dev/null || finish "test server died"; sleep 10; done
    for ts in wgo fineart100; do for m in task notask; do mkdir -p $T/$ts/$m
        $PY -m benchmark.label --root $P/data/$ts --out $T/$ts/$m/preds.jsonl --base-url http://127.0.0.1:8000/v1 --model $BEST \
            --task-mode $([ $m = task ] && echo given || echo none) --frames 5 --workers 8 > $T/$ts/$m/label.log 2>&1 || finish "label $ts $m failed"
    done; done
    kill $SP; wait $SP 2>/dev/null; sleep 10
    $W/.venv/bin/vllm serve $W/models/judge --served-model-name Qwen/Qwen3-32B-AWQ --host 127.0.0.1 --port 8001 --max-model-len 4096 \
        $SERVE_ARGS > $E/judge_serve.log 2>&1 & SP=$!
    until curl -sf localhost:8001/v1/models >/dev/null; do kill -0 $SP 2>/dev/null || finish "judge server died"; sleep 10; done
    for ts in wgo fineart100; do cl=episode; [ $ts = fineart100 ] && cl=task; for m in task notask; do
        $PY -m benchmark.judge --root $P/data/$ts --preds $T/$ts/$m/preds.jsonl --out $T/$ts/$m/judged.jsonl \
            --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ --cache $E/judge_cache.jsonl > $T/$ts/$m/judge.log 2>&1
        $PY -m benchmark.score --root $P/data/$ts --judged $T/$ts/$m/judged.jsonl --preds $T/$ts/$m/preds.jsonl --cluster $cl \
            --out $T/$ts/$m/score.json > $T/$ts/$m/score.log 2>&1
        log "test $ts $m $($PY -c "import json,sys; print(round(json.load(open(sys.argv[1]))['subset_avg']*100,1))" $T/$ts/$m/score.json)"
    done; done
    kill $SP
    gcloud storage rsync -r $E "$B/runs/$RUN/eval" >/dev/null && echo ok | gcloud storage cp - "$B/runs/$RUN/eval/DONE" >/dev/null
    finish "eval27 done" ;;

check)     # reward-judge check before GRPO: Qwen3.5-4B re-judges val pairs already judged by the 32B judge
    OUT=checks/reward_judge
    gcloud storage ls "$B/$OUT/check_judge.json" >/dev/null 2>&1 && finish "already done"
    setup_env; fetch_repo
    mkdir -p $W/chk && gcloud storage cp "$B/$OUT/check_inputs.tar.gz" $W/chk/ >/dev/null && tar xzf $W/chk/check_inputs.tar.gz -C $W/chk \
        || finish "cannot fetch check inputs"
    cd $W/repo
    $W/.venv/bin/vllm serve Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
        --served-model-name Qwen/Qwen3.5-4B --port 8010 --host 127.0.0.1 --max-model-len 4096 --max-num-seqs 64 \
        --gpu-memory-utilization 0.85 > $W/logs/reward_judge.log 2>&1 & JUDGE=$!
    until curl -sf localhost:8010/v1/models >/dev/null; do kill -0 $JUDGE 2>/dev/null || finish "reward judge died"; sleep 10; done
    $W/.venv/bin/python distill/rl/check_judge.py --root $W/chk/eval_val --judged $W/chk/val/s1/judged_*.jsonl \
        --base-url http://127.0.0.1:8010/v1 --model Qwen/Qwen3.5-4B --sample 4000 --out $W/chk/check_judge.json
    RC=$?; kill $JUDGE
    gcloud storage cp $W/chk/check_judge.json "$B/$OUT/check_judge.json" >/dev/null
    finish "check rc=$RC" ;;

grpo)
    RUN=$(md RUN); OUT=runs/$RUN; ARM=$(md ARM); STEPS=$(n=$(md STEPS); echo ${n:-480})
    gcloud storage ls "$(done_marker $OUT)" >/dev/null 2>&1 && finish "already done"
    setup_env; fetch_repo; fetch_data
    mkdir -p $W/$OUT $W/init
    gcloud storage rsync -r "$B/$(md INIT)" $W/init >/dev/null || finish "cannot fetch $(md INIT)"
    if [ "$ARM" = human ]; then LAB=$W/data/split/grpo.jsonl
    else mkdir -p $W/labels/grpo   # GRPO_LABELS=<bucket path under $B>: another reward reference (default: the Neon labels)
         gcloud storage cp "$B/$(n=$(md GRPO_LABELS); echo ${n:-labels/neon-medium/grpo-0-6017/labels.jsonl})" $W/labels/grpo/labels.jsonl >/dev/null \
             || finish "cannot fetch GRPO labels"
         LAB=$W/labels/grpo/labels.jsonl; fi
    gcloud storage rsync -r "$B/$OUT" $W/$OUT >/dev/null 2>&1 || true
    RESUME=$(latest_state $W/$OUT)
    BASE=$(model_4b); cd $W/repo
    CUDA_VISIBLE_DEVICES=$LAST $W/.venv/bin/vllm serve Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
        --served-model-name Qwen/Qwen3.5-4B --port 8010 --host 127.0.0.1 --max-model-len 4096 --max-num-seqs 64 \
        --gpu-memory-utilization 0.85 > $W/logs/reward_judge.log 2>&1 & JUDGE=$!
    until curl -sf localhost:8010/v1/models >/dev/null; do kill -0 $JUDGE 2>/dev/null || finish "reward judge died"; sleep 10; done
    ( while true; do sleep 600; gcloud storage rsync -r $W/$OUT "$B/$OUT" >/dev/null 2>&1; done ) & SYNC=$!
    ( while true; do echo "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr '\n' ' ')" >> $W/$OUT/vram.txt; sleep 10; done ) & VRAM=$!
    CUDA_VISIBLE_DEVICES=$POL $TR --nproc_per_node $((NG - 1)) distill/rl/grpo.py --model_dir "$BASE" --sft_adapter $W/init \
        --train $W/data/split/grpo.jsonl --labels $LAB --order_start 0 --order_end 6017 --frames_root $W/frames \
        --out_dir $W/$OUT --judge_url http://127.0.0.1:8010/v1 --judge_model Qwen/Qwen3.5-4B --steps $STEPS \
        --save_steps $(n=$(md SAVE); echo ${n:-80,160,240,320,400,480}) --seed $(md SEED) --task_dropout \
        --vram_budget_mib 39000 --gen_batch $(n=$(md GEN_BATCH); echo ${n:-1}) $([ "$(md DS)" = 1 ] && echo --dynamic) \
        ${RESUME:+--resume_from $RESUME} 2>&1 | tee -a $W/$OUT/train.log
    RC=${PIPESTATUS[0]}; kill $SYNC $VRAM $JUDGE
    gcloud storage rsync -r $W/$OUT "$B/$OUT" >/dev/null
    [ $RC = 0 ] && [ -f $W/$OUT/adapter_step$STEPS/adapter_config.json ] && echo ok | gcloud storage cp - "$(done_marker $OUT)" >/dev/null
    finish "grpo rc=$RC" ;;

smoke)     # new-student smoke test (>= 2 GPUs: training on all, vLLM on the last), metadata STUDENT and RUN. Writes $B/runs/<RUN>/ (logs and JSON only).
    RUN=$(md RUN); OUT=$W/runs/$RUN; mkdir -p $OUT
    setup_env; fetch_repo; fetch_data
    $W/.venv/bin/python -c "import fla" 2>/dev/null || $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python flash-linear-attention
    timeout 1200 $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python causal-conv1d >$OUT/causal_conv1d_install.log 2>&1 || log "causal-conv1d not installed"
    $W/.venv/bin/python -c "import torch, transformers; print('V3|smoke env transformers', transformers.__version__, torch.cuda.get_device_name(0))
for m in ('fla', 'causal_conv1d'):
    try: __import__(m); print('V3|smoke', m, 'ok')
    except Exception as e: print('V3|smoke', m, 'missing', type(e).__name__)"
    BASE=$(model_4b); PY=$W/.venv/bin/python; VL=$W/.venv/bin/vllm
    mkdir -p $W/labels/sft $W/labels/grpo
    gcloud storage cp "$B/labels/neon-medium/sft-0-34000/labels.jsonl" $W/labels/sft/ >/dev/null
    gcloud storage cp "$B/labels/neon-medium/grpo-0-6017/labels.jsonl" $W/labels/grpo/ >/dev/null
    $W/.venv/bin/hf download TieuDaoChanNhan/egolabel-val --repo-type dataset --local-dir $W/val_root >/dev/null 2>&1
    [ -d $W/val_root/frames/hdepic ] || { mkdir -p $W/val_root/frames && tar xf $W/val_root/frames.tar -C $W/val_root/frames; }
    cd $W/repo; export PYTHONPATH=$W/repo
    up() { gcloud storage rsync -r -x '.*adapter_model.*|.*trainer_state.*|.*optimizer.*' $OUT "$B/runs/$RUN" >/dev/null 2>&1; }
    serve() {   # serve <gpu> <port> <log> <model dir> [args]: start vLLM and wait; returns 1 if it dies
        local g=$1 p=$2 l=$3; shift 3
        CUDA_VISIBLE_DEVICES=$g VLLM_ALLOW_RUNTIME_LORA_UPDATING=True $VL serve "$@" --port $p --host 127.0.0.1 \
            --max-model-len 8192 --limit-mm-per-prompt '{"image": 5}' --gpu-memory-utilization 0.85 > $l 2>&1 & SP=$!
        until curl -sf localhost:$p/v1/models >/dev/null; do kill -0 $SP 2>/dev/null || return 1; sleep 10; done; }
    unserve() { kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 10; }
    # 1) prompt check: generation prompt is a token prefix of the training sequence, thinking off
    $PY distill/v3/smoke/prefix_check.py --model-dir $BASE --rows $W/data/split/sft.jsonl --labels $W/labels/sft/labels.jsonl \
        --frames-root $W/frames --n 5 --out $OUT/prefix_check.json > $OUT/prefix_check.log 2>&1; log "smoke prefix rc=$? $(grep -m1 PREFIX $OUT/prefix_check.log)"
    # 2) SFT, 3,200 segments (200 steps), LoRA on every language-model projection; after a preemption it
    #    continues from its last state, and is skipped once the adapter exists
    if [ ! -f $OUT/sft/adapter_step200/adapter_config.json ]; then
        RS=$(latest_state $OUT/sft)
        $TR --nproc_per_node $NG distill/sft/train_lora.py --model-dir "$BASE" --arm cleaned --train $W/data/split/sft.jsonl \
            --labels-cleaned $W/labels/sft/labels.jsonl --order-start 0 --order-end 3200 --frames-root $W/frames \
            --out-dir $OUT/sft --warmup-steps 8 --checkpoint-samples 3200 --state-samples 3200 --seed 0 \
            --resume-every-samples 512 --vram-budget-mib 39000 --task-dropout ${RS:+--resume-from $RS} >> $OUT/sft.log 2>&1
    fi
    log "smoke sft rc=$? $(grep -m1 'lora_modules' $OUT/sft.log) $(grep -m1 'trainable params' $OUT/sft.log) | $(grep TRAIN $OUT/sft.log | sed -n '1p;$p' | tr '\n' ' ')"
    grep -i -m3 "fast path\|nan" $OUT/sft.log | sed 's/^/V3|smoke sft note: /'
    A=$(ls -d $OUT/sft/adapter_step* 2>/dev/null | tail -1); up
    [ -n "$A" ] || finish "smoke: no SFT adapter"
    # 3) vLLM with the LoRA adapter: token check, 200 val segments per mode, runtime LoRA loading, rollout timing
    if serve $LAST 8000 $OUT/vllm_lora.log $BASE --served-model-name base --enable-lora --max-lora-rank 16 --lora-modules smoke=$A; then
        log "smoke vllm lora serve ok"
        $PY distill/sft/check_token_match.py --model-dir $BASE --served-name base --base-url http://127.0.0.1:8000/v1 \
            --rows $W/data/split/sft.jsonl --frames-root $W/frames --n 5 --out $OUT/token_check.json > $OUT/token_check.log 2>&1
        log "smoke token check rc=$? $(tail -1 $OUT/token_check.log)"
        for m in given none; do $PY -m benchmark.label --root $W/val_root --frames-root $W/val_root/frames --model smoke \
            --task-mode $m --limit 200 --workers 16 --out $OUT/preds_lora_$m.jsonl > $OUT/label_lora_$m.log 2>&1
            log "smoke label lora $m $(tail -1 $OUT/label_lora_$m.log)"; done
        t=$(date +%s.%N); r=$(curl -s -o /dev/null -w '%{http_code}' -X POST localhost:8000/v1/load_lora_adapter \
            -H 'Content-Type: application/json' -d "{\"lora_name\": \"smoke2\", \"lora_path\": \"$A\"}")
        log "smoke runtime lora load http=$r seconds=$(python3 -c "import sys,time; print(round(time.time()-float(sys.argv[1]),1))" $t)"
        $PY distill/v3/smoke/rollout_time.py --base-url http://127.0.0.1:8000/v1 --model smoke2 --rows $W/data/split/grpo.jsonl \
            --frames-root $W/frames --segments 12 --repeats 3 --out $OUT/rollout_time.json > $OUT/rollout_time.log 2>&1
        log "smoke $(tail -1 $OUT/rollout_time.log | cut -c1-200)"
        unserve
    else log "smoke vllm lora serve FAILED: $(grep -i -m3 'error' $OUT/vllm_lora.log | tr '\n' ' ' | cut -c1-400)"; unserve; fi
    # 4) the same adapter merged into the weights: serve, label the same segments, compare with LoRA serving
    $PY distill/v3/merge_adapter.py --base $BASE --adapter $A --out $W/merged_smoke > $OUT/merge.log 2>&1; log "smoke merge rc=$?"
    if serve $LAST 8000 $OUT/vllm_merged.log $W/merged_smoke --served-model-name merged; then
        for m in given none; do $PY -m benchmark.label --root $W/val_root --frames-root $W/val_root/frames --model merged \
            --task-mode $m --limit 200 --workers 16 --out $OUT/preds_merged_$m.jsonl > $OUT/label_merged_$m.log 2>&1
            [ -f $OUT/preds_lora_$m.jsonl ] && log "smoke $($PY distill/v3/smoke/compare_preds.py $OUT/preds_lora_$m.jsonl $OUT/preds_merged_$m.jsonl)"
            log "smoke label merged $m $(tail -1 $OUT/label_merged_$m.log)"; done
        unserve
    else log "smoke merged serve FAILED"; unserve; fi
    rm -rf $W/merged_smoke; up
    # 5) GRPO with DS, 10 steps from the smoke adapter: policy on all GPUs but the last (4 candidates per GPU
    #    sampled at once), reward judge on the last GPU, time per phase
    CUDA_VISIBLE_DEVICES=$LAST $VL serve Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
        --served-model-name Qwen/Qwen3.5-4B --port 8010 --host 127.0.0.1 --max-model-len 4096 --max-num-seqs 64 \
        --gpu-memory-utilization 0.85 > $OUT/reward_judge.log 2>&1 & JUDGE=$!
    until curl -sf localhost:8010/v1/models >/dev/null; do kill -0 $JUDGE 2>/dev/null || break; sleep 10; done
    CUDA_VISIBLE_DEVICES=$POL $TR --nproc_per_node $((NG - 1)) distill/rl/grpo.py --model_dir $BASE --sft_adapter $A --train $W/data/split/grpo.jsonl \
        --labels $W/labels/grpo/labels.jsonl --order_start 0 --order_end 6017 --frames_root $W/frames --out_dir $OUT/grpo \
        --judge_url http://127.0.0.1:8010/v1 --judge_model Qwen/Qwen3.5-4B --steps 10 --save_steps 10 --seed 0 \
        --task_dropout --vram_budget_mib 39000 --dynamic --gen_batch 4 > $OUT/grpo.log 2>&1
    log "smoke grpo rc=$? $(grep "'step'" $OUT/grpo.log | tail -1)"
    kill $JUDGE; up
    finish "smoke" ;;

zs)        # student screen (2 GPUs): zero-shot val of candidate students on GPU 0, while GPU 1 times SFT;
           # then a short GRPO timing on both GPUs. MODELS = repo@rev;repo@rev;... ; SPEED = repo@rev of the
           # student to time. A gated repo is read with a token written once to the FIFO /run/hf_token
           # (kept in memory only). Outputs: $B/zs/<name>/ and $B/zs/speed/.
    OUT=zs; gcloud storage ls "$B/$OUT/DONE" >/dev/null 2>&1 && finish "already done"
    setup_env; fetch_repo; fetch_data
    $W/.venv/bin/python -c "import fla" 2>/dev/null || $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python flash-linear-attention
    HF=$W/.venv/bin/hf; mkdir -p $W/models $W/zsout $W/speed
    $HF download TieuDaoChanNhan/egolabel-val --repo-type dataset --exclude "*.tar" --local-dir $W/val_root >/dev/null 2>&1 || finish "cannot fetch val"
    ln -sfn $W/val_root $W/eval_val; ln -sfn $W/val_root/frames $W/val_frames
    $HF download Qwen/Qwen3-32B-AWQ --revision 0499c3ac83fdef8810b907a23894ba91e95eddd8 --local-dir $W/models/judge >/dev/null 2>&1 || finish "cannot fetch judge"
    get() {   # get <repo@rev> -> local dir; gated repos wait for the token FIFO
        local r=${1%@*} v=${1#*@} d=$W/models/$(basename ${1%@*})
        [ -f $d/.ok ] && { echo $d; return; }
        if ! $HF download $r --revision $v --local-dir $d >/dev/null 2>&1; then
            [ -p /run/hf_token ] || mkfifo -m 600 /run/hf_token
            log "waiting for a token for $r" >&2
            HF_TOKEN=$(timeout 7200 cat /run/hf_token | tr -d '\r\n') $HF download $r --revision $v --local-dir $d >/dev/null 2>&1 || { log "cannot fetch $r" >&2; return 1; }
        fi
        touch $d/.ok; echo $d
    }
    mkdir -p $W/labels/sft; gcloud storage cp "$B/labels/neon-medium/sft-0-34000/labels.jsonl" $W/labels/sft/ >/dev/null
    cd $W/repo
    # GPU 1: SFT timing of the SPEED student and of Qwen3-VL-4B (same data, 3,200 segments each)
    (   export CUDA_VISIBLE_DEVICES=1
        for m in "$(md SPEED)" "Qwen/Qwen3-VL-4B-Instruct@ebb281ec70b05090aa6165b016eac8ec08e71b17"; do
            d=$(get "$m") || continue; n=$(basename $d)
            $W/.venv/bin/python distill/sft/train_lora.py --model-dir $d --arm cleaned --train $W/data/split/sft.jsonl \
                --labels-cleaned $W/labels/sft/labels.jsonl --order-start 0 --order-end 3200 --frames-root $W/frames \
                --out-dir $W/speed/sft-$n --warmup-steps 8 --checkpoint-samples 3200 --state-samples 3200 \
                --seed 0 --vram-budget-mib 39000 --task-dropout > $W/speed/sft-$n.log 2>&1
            log "speed sft $n rc=$? $(grep TRAIN $W/speed/sft-$n.log | tail -1)"
        done ) & SPEEDJOB=$!
    # GPU 0: zero-shot val of each candidate
    IFS=';' read -ra MS <<< "$(md MODELS)"
    for m in "${MS[@]}"; do
        d=$(get "$m") || continue; n=zs-$(basename $d | tr 'A-Z.' 'a-z-')
        CUDA_VISIBLE_DEVICES=0 V=$W REPO=$W/repo PY=$W/.venv/bin/python VLLM=$W/.venv/bin/vllm BASE=$d JUDGE=$W/models/judge \
            bash distill/v3/val_eval.sh $W/zsout/$n $n=none > $W/zsout/$n.log 2>&1
        log "zs $n rc=$? $(cat $W/zsout/$n/score_${n}_task.json 2>/dev/null | head -c 120)"
        gcloud storage rsync -r $W/zsout "$B/$OUT" >/dev/null 2>&1
    done
    wait $SPEEDJOB
    # GRPO timing: 20 steps from the SPEED student's SFT adapter; reward judge on GPU 1 as in the real runs
    S=$(md SPEED); d=$W/models/$(basename ${S%@*}); n=$(basename $d)
    A=$(ls -d $W/speed/sft-$n/adapter_step* 2>/dev/null | tail -1)
    mkdir -p $W/labels/grpo; gcloud storage cp "$B/labels/neon-medium/grpo-0-6017/labels.jsonl" $W/labels/grpo/ >/dev/null
    if [ -n "$A" ]; then
        CUDA_VISIBLE_DEVICES=1 $W/.venv/bin/vllm serve Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a \
            --served-model-name Qwen/Qwen3.5-4B --port 8010 --host 127.0.0.1 --max-model-len 4096 --max-num-seqs 64 \
            --gpu-memory-utilization 0.85 > $W/logs/reward_judge.log 2>&1 & JUDGE=$!
        until curl -sf localhost:8010/v1/models >/dev/null; do kill -0 $JUDGE 2>/dev/null || break; sleep 10; done
        CUDA_VISIBLE_DEVICES=0 $W/.venv/bin/python distill/rl/grpo.py --model_dir $d --sft_adapter $A \
            --train $W/data/split/grpo.jsonl --labels $W/labels/grpo/labels.jsonl --order_start 0 --order_end 6017 \
            --frames_root $W/frames --out_dir $W/speed/grpo-$n --judge_url http://127.0.0.1:8010/v1 \
            --judge_model Qwen/Qwen3.5-4B --steps 20 --save_steps 20 --seed 0 --task_dropout --vram_budget_mib 39000 \
            --dynamic > $W/speed/grpo-$n.log 2>&1
        log "speed grpo $n rc=$? $(grep "'step'" $W/speed/grpo-$n.log | tail -1)"
        kill $JUDGE
    else log "no SFT adapter for $n: GRPO timing skipped"; fi
    rm -rf $W/speed/*/adapter_step* $W/speed/*/resume_step*
    gcloud storage rsync -r $W/speed "$B/$OUT/speed" >/dev/null 2>&1
    gcloud storage rsync -r $W/zsout "$B/$OUT" >/dev/null 2>&1
    echo ok | gcloud storage cp - "$B/$OUT/DONE" >/dev/null
    finish "zs" ;;

*) log "unknown job '$JOB'"; finish unknown ;;
esac
