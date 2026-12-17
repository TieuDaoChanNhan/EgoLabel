#!/usr/bin/env bash
# v4_grpo.sh RUN MODEL_DIR INIT_ADAPTER STEPS SAVE VRAM_MIB JUDGE_UTIL   (policy + reward judge on one GPU) [env GRPO_LABELS: reward labels]
set -uo pipefail
RUN=$1 M=$2 INIT=$3 STEPS=$4 SAVE=$5 VR=$6 JU=$7
V=$HOME/v4; OUT=$V/runs/$RUN; mkdir -p $OUT; PY=$HOME/bench2/.venv-vllm/bin
cd $V/repo; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$V/repo
$PY/vllm serve $HOME/v3/models/Qwen3.5-4B --served-model-name Qwen/Qwen3.5-4B --port 8010 --host 127.0.0.1 \
  --max-model-len 4096 --max-num-seqs 32 --gpu-memory-utilization $JU --enforce-eager > $OUT/judge.log 2>&1 & J=$!
echo $J > $OUT/judge.pid
until curl -sf localhost:8010/v1/models >/dev/null; do kill -0 $J 2>/dev/null || { echo "V4|judge died"; exit 1; }; sleep 10; done
RS=$(ls -d $OUT/adapter_step* $OUT/resume_step* 2>/dev/null | while read d; do [ -f $d/trainer_state.pt ] && echo "${d##*_step} $d"; done | sort -n | tail -1 | cut -d' ' -f2)
echo "V4|$(date -u +%FT%TZ)|grpo start $RUN resume=${RS:-none}"
$PY/torchrun --standalone --nproc_per_node 1 distill/rl/grpo.py --model_dir $M --sft_adapter $INIT \
  --train $V/data/split/grpo.jsonl --labels ${GRPO_LABELS:-$V/data/labels/grpo/labels.jsonl} --order_start 0 --order_end 6017 \
  --frames_root $V/frames --out_dir $OUT --judge_url http://127.0.0.1:8010/v1 --judge_model Qwen/Qwen3.5-4B \
  --steps $STEPS --save_steps $SAVE --seed 0 --task_dropout --vram_budget_mib $VR --gen_batch 1 --dynamic \
  ${RS:+--resume_from $RS} 2>&1 | tee -a $OUT/train.log
RC=${PIPESTATUS[0]}; kill $J; wait $J 2>/dev/null
echo "V4|$(date -u +%FT%TZ)|grpo end $RUN rc=$RC"; exit $RC
