#!/usr/bin/env bash
# 5090 driver v2: B val -> control SFT (same 8k rows, teacher labels) -> control val -> B GRPO -> 2B. Aborts on failure.
set -uo pipefail
V=$HOME/v4; L=$V/logs/driver.log; PY=$HOME/bench2/.venv-vllm/bin; M=$HOME/v3/models
log(){ echo "V4|$(date -u +%FT%TZ)|$*" | tee -a $L; }
valq(){ local b=$1 g=$2; shift 2
  env V=$HOME/v3 PY=$PY/python VLLM=$PY/vllm BASE=$b JUDGE=$HOME/bench/models/Qwen3-32B-AWQ \
    bash $HOME/v3/repo/distill/v3/val_eval.sh $V/val_out/$g "$@" >> $V/logs/val_$g.log 2>&1; local rc=$?; log "val $g rc=$rc $*"; return $rc; }
step(){ "$@" >> $L 2>&1 || { log "ABORT: $*"; exit 1; }; }
log "driver2 start"
while pgrep -f "distill/sft/train_lora.py" >/dev/null; do sleep 20; done
[ -d $V/runs/b-rw-sft/adapter_step500 ] || { log "ABORT: no final B adapter"; exit 1; }
B4=$M/Qwen3-VL-4B-Instruct
valq $B4 b4 rw4k=$V/runs/b-rw-sft/adapter_step250 rw8k=$V/runs/b-rw-sft/adapter_step500 || { log "ABORT val B"; exit 1; }
# control: the same rows, labels written by the teacher (no rewrite)
step bash $V/v4_sft.sh b-ctrl-sft $B4 $V/data/labels/sft/labels.jsonl 8000 "4000 8000" 26000
for i in 1 2 3 4; do [ -d $V/runs/b-ctrl-sft/adapter_step500 ] && break; sleep 30; done
[ -d $V/runs/b-ctrl-sft/adapter_step500 ] || ln -s $V/runs/b-ctrl-sft/adapter_step$(ls -d $V/runs/b-ctrl-sft/adapter_step* | sed 's/.*_step//' | sort -n | tail -1) $V/runs/b-ctrl-sft/adapter_step500
valq $B4 b4 ctrl8k=$V/runs/b-ctrl-sft/adapter_step500 || { log "ABORT val ctrl"; exit 1; }
# B: GRPO from the rewrite SFT
step bash $V/v4_grpo.sh b-rw-grpo $B4 $V/runs/b-rw-sft/adapter_step500 480 80,160,240,320,400,480 20000 0.30
valq $B4 b4 $(for s in 160 320 480; do echo rwg$s=$V/runs/b-rw-grpo/adapter_step$s; done) || { log "ABORT val B grpo"; exit 1; }
# 2B scaling point
M2=$M/Qwen3-VL-2B-Instruct
step bash $V/v4_sft.sh a2b-sft $M2 $V/data/labels/sft/labels.jsonl 8000 "4000 8000" 26000
[ -d $V/runs/a2b-sft/adapter_step500 ] || ln -s $V/runs/a2b-sft/adapter_step$(ls -d $V/runs/a2b-sft/adapter_step* | sed 's/.*_step//' | sort -n | tail -1) $V/runs/a2b-sft/adapter_step500
valq $M2 a2b sft8k=$V/runs/a2b-sft/adapter_step500 || { log "ABORT val 2B"; exit 1; }
step bash $V/v4_grpo.sh a2b-grpo $M2 $V/runs/a2b-sft/adapter_step500 480 80,160,240,320,400,480 20000 0.30
valq $M2 a2b $(for s in 160 320 480; do echo g$s=$V/runs/a2b-grpo/adapter_step$s; done)
log "driver2 done"
