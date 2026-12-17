#!/usr/bin/env bash
# Gemma again with a 24k context (32k did not fit the KV cache); same steps as in run5090_v3.sh.
# Runs after the main C0 script so /dev/shm is free. The model copy stays in /dev/shm (gone at reboot).
set -uo pipefail
C=$HOME/c0; T=/dev/shm/c0; VL=$HOME/bench2/.venv-vllm/bin; H=$T/venv/bin; W=$HOME/bench2/data/wgo; L=$C/run.log
export HF_HOME=$T/hf
log(){ echo "C0|$(date -u +%FT%TZ)|$*" | tee -a $L; }
serve(){ local path=$1 name=$2 port=$3; shift 3
  $VL/vllm serve $path --served-model-name $name --host 127.0.0.1 --port $port --gpu-memory-utilization 0.92 "$@" > $C/serve_retry.log 2>&1 &
  SP=$!; for _ in $(seq 180); do sleep 10; curl -sf http://127.0.0.1:$port/v1/models >/dev/null && return 0; kill -0 $SP 2>/dev/null || break; done; stop; return 1; }
stop(){ kill $SP 2>/dev/null; sleep 20; kill -9 $SP 2>/dev/null; SP=; }
tag=gemma4-31b name=google/gemma-4-31B-it D=$T/models/gemma4-31b R=$C/runs/cs-gemma4-31b
until grep -qE "c0-5090 done" $L; do sleep 60; done
log "$tag retry: download"
E="ssh -p ${STAGE_PORT:-22} -i $C/xfer_key -o BatchMode=yes -o IdentitiesOnly=yes -o LogLevel=ERROR -o ConnectTimeout=15"
mkdir -p $D && rsync -a --exclude .cache -e "$E" $STAGE_HOST:gemma4-31b/ $D/ > $C/dl_${tag}_retry.log 2>&1 || { log "$tag retry: FAILED download"; exit 1; }
serve $D $name 8000 --max-model-len 24576 --limit-mm-per-prompt '{"image": 64}' --max-num-seqs 4 --trust-remote-code || { log "$tag retry: FAILED serve"; exit 1; }
log "$tag retry: annotate"
$H/subtask-eval annotate contact_sheet --config $C/wgoj/configs/cs-qwen36-27b.json --model $name --root $W --out $R \
  --base-url http://127.0.0.1:8000/v1 >> $C/annotate_$tag.log 2>&1; rc=$?
[ -f $C/flora_segments.jsonl ] && { $H/python $C/caption_segments.py $C/flora_segments.jsonl $C/flora_gemma.jsonl http://127.0.0.1:8000/v1 $name >> $C/caption.log 2>&1 || log "flora captions: FAILED"; }
stop
[ $rc = 0 ] || { log "$tag retry: FAILED annotate"; exit 1; }
$H/subtask-eval score --root $W --run $R --write-pairs >> $L 2>&1 || { log "$tag retry: FAILED score"; exit 1; }
serve $HOME/bench2/models/Qwen3-32B-AWQ Qwen/Qwen3-32B-AWQ 8001 --max-model-len 8192 || { log "$tag retry: judge server FAILED"; exit 1; }
$H/subtask-eval judge --run $R --model Qwen/Qwen3-32B-AWQ --base-url http://127.0.0.1:8001/v1 >> $L 2>&1 && $H/subtask-eval score --root $W --run $R >> $L 2>&1 && log "$tag retry: scored"
if [ -f $C/flora_gemma.jsonl ]; then F=$C/runs/flora-gemma
  $H/python -m subtask_eval.annotators.imported --format jsonl --src $C/flora_gemma.jsonl --root $W --out $F --name flora-gemma >> $L 2>&1
  $H/subtask-eval score --root $W --run $F --write-pairs >> $L 2>&1
  $H/subtask-eval judge --run $F --model Qwen/Qwen3-32B-AWQ --base-url http://127.0.0.1:8001/v1 >> $L 2>&1 && $H/subtask-eval score --root $W --run $F >> $L 2>&1 && log "flora-gemma: scored"
fi
stop
log "gemma retry done"
