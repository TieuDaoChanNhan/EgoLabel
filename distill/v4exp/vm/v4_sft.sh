#!/usr/bin/env bash
# v4_sft.sh RUN MODEL_DIR LABELS ORDER_END "CKPTS" VRAM_MIB   (single GPU, resumes from its last state)
set -uo pipefail
RUN=$1 M=$2 LAB=$3 END=$4 CK=$5 VR=$6
V=$HOME/v4; OUT=$V/runs/$RUN; mkdir -p $OUT; PY=$HOME/bench2/.venv-vllm/bin
cd $V/repo; export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTHONPATH=$V/repo
RS=$(ls -d $OUT/adapter_step* 2>/dev/null | while read d; do [ -f $d/trainer_state.pt ] && echo "${d##*_step} $d"; done | sort -n | tail -1 | cut -d' ' -f2)
echo "V4|$(date -u +%FT%TZ)|sft start $RUN resume=${RS:-none}"
$PY/torchrun --standalone --nproc_per_node 1 distill/sft/train_lora.py --model-dir $M --arm cleaned --train $V/data/split/sft.jsonl \
  --labels-cleaned $LAB --order-start 0 --order-end $END --frames-root $V/frames --out-dir $OUT --warmup-steps 8 \
  --checkpoint-samples $CK --state-samples $CK --resume-every-samples 512 --seed 0 --vram-budget-mib $VR --task-dropout \
  ${RS:+--resume-from $RS} 2>&1 | tee -a $OUT/train.log
RC=${PIPESTATUS[0]}; echo "V4|$(date -u +%FT%TZ)|sft end $RUN rc=$RC"; exit $RC
