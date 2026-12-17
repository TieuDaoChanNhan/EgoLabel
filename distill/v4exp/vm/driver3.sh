#!/usr/bin/env bash
# 5090 driver v3: B1 val -> B2 (SDFT-style rewrite with own-label shots) -> control SFT -> B2 SFT -> val -> GRPO on B2 -> 2B. Aborts on failure.
set -uo pipefail
V=$HOME/v4; L=$V/logs/driver.log; PY=$HOME/bench2/.venv-vllm/bin; M=$HOME/v3/models
log(){ echo "V4|$(date -u +%FT%TZ)|$*" | tee -a $L; }
valq(){ local b=$1 g=$2; shift 2
  env V=$HOME/v3 PY=$PY/python VLLM=$PY/vllm BASE=$b JUDGE=$HOME/bench/models/Qwen3-32B-AWQ \
    bash $HOME/v3/repo/distill/v3/val_eval.sh $V/val_out/$g "$@" >> $V/logs/val_$g.log 2>&1; local rc=$?; log "val $g rc=$rc $*"; return $rc; }
step(){ "$@" >> $L 2>&1 || { log "ABORT: $*"; exit 1; }; }
serve(){ local p=$1 lg=$2; shift 2; $PY/vllm serve "$@" --port $p --host 127.0.0.1 --max-model-len 8192 --gpu-memory-utilization 0.85 > $lg 2>&1 & SP=$!
  until curl -sf localhost:$p/v1/models >/dev/null; do kill -0 $SP 2>/dev/null || { log "ABORT server died $lg"; exit 1; }; sleep 10; done; }
unserve(){ kill $SP 2>/dev/null; wait $SP 2>/dev/null; sleep 10; }
cd $V/repo; export PYTHONPATH=$V/repo
SR(){ $PY/python distill/v4exp/self_rewrite.py --train $V/data/split/sft.jsonl --labels $V/data/labels/sft/labels.jsonl --order-end 8000 \
        --frames-root $V/frames --out $R2/labels.jsonl "$@" >> $L 2>&1 || { log "ABORT self_rewrite $*"; exit 1; }; }
log "driver3 start"
while pgrep -f "distill/sft/train_lora.py" >/dev/null; do sleep 20; done
[ -d $V/runs/b-rw-sft/adapter_step500 ] || { log "ABORT: no final B1 adapter"; exit 1; }
B4=$M/Qwen3-VL-4B-Instruct
valq $B4 b4 rw4k=$V/runs/b-rw-sft/adapter_step250 rw8k=$V/runs/b-rw-sft/adapter_step500 || { log "ABORT val B1"; exit 1; }
# B2: SDFT-style rewrite, with the base model's own matching labels as examples
R2=$V/data/labels/rewrite8k_v2; mkdir -p $R2
if [ ! -s $R2/labels.jsonl ]; then
  serve 8000 $V/logs/b2_zs.log $B4 --served-model-name base --limit-mm-per-prompt '{"image": 5}'; SR --stage zs --url http://127.0.0.1:8000/v1 --model base; unserve
  serve 8010 $V/logs/b2_j1.log $M/Qwen3.5-4B --served-model-name Qwen/Qwen3.5-4B; SR --stage shots --url http://127.0.0.1:8010/v1 --model Qwen/Qwen3.5-4B; unserve
  serve 8000 $V/logs/b2_rw.log $B4 --served-model-name base --limit-mm-per-prompt '{"image": 5}'; SR --stage rewrite --url http://127.0.0.1:8000/v1 --model base; unserve
  serve 8010 $V/logs/b2_j2.log $M/Qwen3.5-4B --served-model-name Qwen/Qwen3.5-4B; SR --stage judge --url http://127.0.0.1:8010/v1 --model Qwen/Qwen3.5-4B; unserve
fi
[ -s $R2/labels.jsonl ] || { log "ABORT: B2 labels missing"; exit 1; }
# control: same rows, teacher labels
step bash $V/v4_sft.sh b-ctrl-sft $B4 $V/data/labels/sft/labels.jsonl 8000 "4000 8000" 26000
step bash $V/v4_sft.sh b2-sft $B4 $R2/labels.jsonl 8000 "4000 8000" 26000
for r in b-ctrl-sft b2-sft; do [ -d $V/runs/$r/adapter_step500 ] || ln -s $V/runs/$r/adapter_step$(ls -d $V/runs/$r/adapter_step* | sed 's/.*_step//' | sort -n | tail -1) $V/runs/$r/adapter_step500; done
valq $B4 b4 ctrl8k=$V/runs/b-ctrl-sft/adapter_step500 b2_8k=$V/runs/b2-sft/adapter_step500 || { log "ABORT val ctrl/B2"; exit 1; }
# B2: GRPO from the B2 SFT
step bash $V/v4_grpo.sh b2-grpo $B4 $V/runs/b2-sft/adapter_step500 480 80,160,240,320,400,480 20000 0.30
valq $B4 b4 $(for s in 160 320 480; do echo b2g$s=$V/runs/b2-grpo/adapter_step$s; done) || { log "ABORT val B2 grpo"; exit 1; }
# 2B scaling point
M2=$M/Qwen3-VL-2B-Instruct
step bash $V/v4_sft.sh a2b-sft $M2 $V/data/labels/sft/labels.jsonl 8000 "4000 8000" 26000
[ -d $V/runs/a2b-sft/adapter_step500 ] || ln -s $V/runs/a2b-sft/adapter_step$(ls -d $V/runs/a2b-sft/adapter_step* | sed 's/.*_step//' | sort -n | tail -1) $V/runs/a2b-sft/adapter_step500
valq $M2 a2b sft8k=$V/runs/a2b-sft/adapter_step500 || { log "ABORT val 2B"; exit 1; }
step bash $V/v4_grpo.sh a2b-grpo $M2 $V/runs/a2b-sft/adapter_step500 480 80,160,240,320,400,480 20000 0.30
valq $M2 a2b $(for s in 160 320 480; do echo g$s=$V/runs/a2b-grpo/adapter_step$s; done)
log "driver3 done"
