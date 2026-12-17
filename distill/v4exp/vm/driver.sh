#!/usr/bin/env bash
# L40S driver: A (8B student, v3 pipeline). Each step skips/resumes when its output exists.
set -uo pipefail
V=$HOME/v4; L=$V/logs/driver.log; PY=$HOME/bench2/.venv-vllm/bin; M=$HOME/v3/models
log(){ echo "V4|$(date -u +%FT%TZ)|$*" | tee -a $L; }
valq(){ local b=$1 g=$2; shift 2
  env V=$HOME/v3 PY=$PY/python VLLM=$PY/vllm BASE=$b JUDGE=$HOME/bench2/models/Qwen3-32B-AWQ \
    bash $HOME/v3/repo/distill/v3/val_eval.sh $V/val_out/$g "$@" >> $V/logs/val_$g.log 2>&1; log "val $g rc=$? $*"; }
log "driver start"
until [ -f $V/frames/.ready ]; do sleep 60; done; log "frames ready"
$PY/python $V/fix_labels.py >> $L 2>&1
until [ -f $M/Qwen3-VL-8B-Instruct/config.json ] && ! pgrep -f "hf download Qwen/Qwen3-VL-8B" >/dev/null; do sleep 60; done
log "8B ready"
# SFT 8B on the whole v3 SFT pool (34k teacher labels), checkpoints at 8k / 16k / 34k
bash $V/v4_sft.sh a8b-sft $M/Qwen3-VL-8B-Instruct $V/data/labels/sft/labels.jsonl 34000 "8000 16000 34000" 40000 >> $L 2>&1 || { log "ABORT: step failed"; exit 1; }
LAST=$V/runs/a8b-sft/adapter_step$(ls -d $V/runs/a8b-sft/adapter_step* | sed 's/.*_step//' | sort -n | tail -1)
valq $M/Qwen3-VL-8B-Instruct a8b sft8k=$V/runs/a8b-sft/adapter_step500 sft16k=$V/runs/a8b-sft/adapter_step1000 sftlast=$LAST
bash $V/v4_grpo.sh a8b-grpo $M/Qwen3-VL-8B-Instruct $LAST 480 80,160,240,320,400,480 33000 0.22 >> $L 2>&1 || { log "ABORT: step failed"; exit 1; }
valq $M/Qwen3-VL-8B-Instruct a8b $(for s in 160 320 480; do echo g$s=$V/runs/a8b-grpo/adapter_step$s; done)
log "driver done"
