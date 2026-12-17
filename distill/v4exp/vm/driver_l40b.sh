#!/usr/bin/env bash
# L40S driver v2: wait for the 8B SFT, val, GRPO (judge gets 30% of the GPU), val. Aborts on failure.
set -uo pipefail
V=$HOME/v4; L=$V/logs/driver.log; PY=$HOME/bench2/.venv-vllm/bin; M=$HOME/v3/models
log(){ echo "V4|$(date -u +%FT%TZ)|$*" | tee -a $L; }
valq(){ local b=$1 g=$2; shift 2
  env V=$HOME/v3 PY=$PY/python VLLM=$PY/vllm BASE=$b JUDGE=$HOME/bench2/models/Qwen3-32B-AWQ \
    bash $HOME/v3/repo/distill/v3/val_eval.sh $V/val_out/$g "$@" >> $V/logs/val_$g.log 2>&1; local rc=$?; log "val $g rc=$rc $*"; return $rc; }
log "driver2 start"
while pgrep -f "distill/sft/train_lora.py" >/dev/null; do sleep 30; done
LAST=$V/runs/a8b-sft/adapter_step$(ls -d $V/runs/a8b-sft/adapter_step* | sed 's/.*_step//' | sort -n | tail -1)
[ -f $LAST/adapter_config.json ] || { log "ABORT: no final 8B adapter"; exit 1; }
log "8B SFT done: $LAST"
B8=$M/Qwen3-VL-8B-Instruct
valq $B8 a8b sft8k=$V/runs/a8b-sft/adapter_step500 sft16k=$V/runs/a8b-sft/adapter_step1000 sftlast=$LAST || { log "ABORT val 8B SFT"; exit 1; }
rm -rf $V/runs/a8b-grpo
bash $V/v4_grpo.sh a8b-grpo $B8 $LAST 480 80,160,240,320,400,480 30000 0.30 >> $L 2>&1 || { log "ABORT: 8B GRPO"; exit 1; }
valq $B8 a8b $(for s in 160 320 480; do echo g$s=$V/runs/a8b-grpo/adapter_step$s; done)
log "driver2 done"
