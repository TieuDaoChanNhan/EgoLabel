#!/usr/bin/env bash
# 5090 driver v4: GRPO-240 from the control SFT and from the B2 SFT (judge gets 42% of the GPU) -> val -> 2B. Aborts on failure.
set -uo pipefail
V=$HOME/v4; L=$V/logs/driver.log; PY=$HOME/bench2/.venv-vllm/bin; M=$HOME/v3/models
log(){ echo "V4|$(date -u +%FT%TZ)|$*" | tee -a $L; }
valq(){ local b=$1 g=$2; shift 2
  env V=$HOME/v3 PY=$PY/python VLLM=$PY/vllm BASE=$b JUDGE=$HOME/bench/models/Qwen3-32B-AWQ \
    bash $HOME/v3/repo/distill/v3/val_eval.sh $V/val_out/$g "$@" >> $V/logs/val_$g.log 2>&1; local rc=$?; log "val $g rc=$rc $*"; return $rc; }
step(){ "$@" >> $L 2>&1 || { log "ABORT: $*"; exit 1; }; }
B4=$M/Qwen3-VL-4B-Instruct; M2=$M/Qwen3-VL-2B-Instruct
log "driver4 start"
for a in ctrl b2; do
  rm -rf $V/runs/$a-grpo
  step bash $V/v4_grpo.sh $a-grpo $B4 $V/runs/$( [ $a = ctrl ] && echo b-ctrl-sft || echo b2-sft )/adapter_step500 240 80,160,240 17500 0.42
  valq $B4 b4 $(for s in 80 160 240; do echo ${a}g$s=$V/runs/$a-grpo/adapter_step$s; done) || { log "ABORT val $a grpo"; exit 1; }
done
step bash $V/v4_sft.sh a2b-sft $M2 $V/data/labels/sft/labels.jsonl 8000 "4000 8000" 26000
[ -d $V/runs/a2b-sft/adapter_step500 ] || ln -s $V/runs/a2b-sft/adapter_step$(ls -d $V/runs/a2b-sft/adapter_step* | sed 's/.*_step//' | sort -n | tail -1) $V/runs/a2b-sft/adapter_step500
valq $M2 a2b sft8k=$V/runs/a2b-sft/adapter_step500 || { log "ABORT val 2B"; exit 1; }
step bash $V/v4_grpo.sh a2b-grpo $M2 $V/runs/a2b-sft/adapter_step500 480 80,160,240,320,400,480 17500 0.42
valq $M2 a2b $(for s in 160 320 480; do echo g$s=$V/runs/a2b-grpo/adapter_step$s; done)
log "driver4 done"
