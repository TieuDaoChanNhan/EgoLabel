#!/usr/bin/env bash
# C0 on the 5090: open VLMs as one-pass annotators on WGO-Bench (zero-shot), judged by Qwen3-32B-AWQ. The disk is full,
# so models live in RAM (/dev/shm), one at a time. A failing model is skipped. Results stay in ~/c0/runs.
set -uo pipefail
C=$HOME/c0; T=/dev/shm/c0; VL=$HOME/bench2/.venv-vllm/bin; H=$T/venv/bin; W=$HOME/bench2/data/wgo; L=$C/run.log
export HF_HOME=$T/hf
log(){ echo "C0|$(date -u +%FT%TZ)|$*" | tee -a $L; }
serve(){ local path=$1 name=$2 port=$3; shift 3
  $VL/vllm serve $path --served-model-name $name --host 127.0.0.1 --port $port --gpu-memory-utilization 0.92 "$@" > $C/serve.log 2>&1 &
  SP=$!; for _ in $(seq 180); do sleep 10; curl -sf http://127.0.0.1:$port/v1/models >/dev/null && return 0; kill -0 $SP 2>/dev/null || break; done; stop; return 1; }
pull(){ # <ready name> <dir under L40 ~/v3/models> <destination>: wait for the L40 download, then copy it
  local E="ssh -p ${STAGE_PORT:-22} -i $C/xfer_key -o BatchMode=yes -o IdentitiesOnly=yes -o LogLevel=ERROR -o ConnectTimeout=15" ok=
  for _ in $(seq 360); do rsync --list-only -e "$E" $STAGE_HOST:_ready_$1 >/dev/null 2>&1 && { ok=1; break; }; sleep 60; done
  [ -n "$ok" ] || return 1
  mkdir -p $3 && rsync -a --exclude .cache -e "$E" $STAGE_HOST:$2/ $3/
}
flora(){
  [ -f $C/runs/flora-tempseg/score_all.json ] && return 0
  log "flora: install and download"
  [ -e $C/wgo ] || ln -s $W $C/wgo
  [ -d $C/Flora ] || git clone -q --depth 1 https://github.com/NVlabs/Flora.git $C/Flora || { log "flora: FAILED clone"; return 1; }
  ( $T/venv-flora/bin/python -c "import torch,transformers,peft,av" 2>/dev/null && exit 0
    export UV_CACHE_DIR=$T/uvcache UV_PYTHON_INSTALL_DIR=$T/uvpy UV_HTTP_TIMEOUT=600 UV_HTTP_RETRIES=8 UV_CONCURRENT_DOWNLOADS=4
    python3 -m venv $T/uvboot && $T/uvboot/bin/pip install -q --no-cache-dir uv && $T/uvboot/bin/uv venv -q --clear --python 3.12 $T/venv-flora \
    && $T/uvboot/bin/uv pip install -q --python $T/venv-flora/bin/python torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 \
    && $T/uvboot/bin/uv pip install -q --python $T/venv-flora/bin/python -r $C/Flora/tempseg/batch_utils/requirements.txt ) > $C/flora_venv.log 2>&1 & VP=$!
  pull 9b Qwen3.5-9B $T/hf/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a > $C/dl_9b.log 2>&1 & DP=$!
  wait $VP || { log "flora: FAILED venv"; kill $DP 2>/dev/null; return 1; }
  log "flora: venv done"
  wait $DP || { log "flora: FAILED download"; return 1; }
  log "flora: segment"
  $T/venv-flora/bin/python $C/flora_seg.py >> $C/flora_seg.log 2>&1 || { log "flora: FAILED segmentation"; return 1; }
  $H/python -m subtask_eval.annotators.imported --format jsonl --src $C/flora_segments.jsonl --root $W --out $C/runs/flora-tempseg --name flora-tempseg >> $L 2>&1 \
    && $H/subtask-eval score --root $W --run $C/runs/flora-tempseg >> $L 2>&1 && log "flora-tempseg: scored"
}
stop(){ kill $SP 2>/dev/null; sleep 20; kill -9 $SP 2>/dev/null; SP=; }
log "start (v3: models are copied from the L40)"
while pgrep -f "[h]f download cyankiwi/Qwen3.8" >/dev/null; do sleep 60; done
mkdir -p $T/models $C/runs
[ -x $H/subtask-eval ] || { python3 -m venv $T/venv && $H/pip install -q -e $C/wgoj > $C/pip.log 2>&1; } || { log "ABORT: harness install"; exit 1; }
for spec in "qwen38-27b cyankiwi/Qwen3.8-27B-AWQ-INT4 Qwen/Qwen3.8-27B" \
            "gemma4-31b cyankiwi/gemma-4-31B-it-AWQ-4bit google/gemma-4-31B-it" \
            "minicpm47-35b cyankiwi/MiniCPM-V-4.7-35B-A3B-AWQ-INT4 openbmb/MiniCPM-V-4.7-35B-A3B"; do
  set -- $spec; tag=$1 repo=$2 name=$3; D=$T/models/$tag; R=$C/runs/cs-$tag
  if [ $tag = gemma4-31b ]; then flora; rm -rf $T/venv-flora $T/uvcache $T/uvboot $T/uvpy $T/hf/hub/models--Qwen--Qwen3.5-9B; fi
  [ -f $R/score_all.json ] && [ -f $R/judged.jsonl ] && continue
  log "$tag: download"; pull $tag $tag $D > $C/dl_$tag.log 2>&1 || { log "$tag: FAILED download"; rm -rf $D; continue; }
  log "$tag: annotate"
  serve $D $name 8000 --max-model-len 32768 --limit-mm-per-prompt '{"image": 64}' --max-num-seqs 4 --trust-remote-code || { log "$tag: FAILED serve"; cp $C/serve.log $C/serve_$tag.log; rm -rf $D; continue; }
  $H/subtask-eval annotate contact_sheet --config $C/wgoj/configs/cs-qwen36-27b.json --model $name --root $W --out $R \
    --base-url http://127.0.0.1:8000/v1 >> $C/annotate_$tag.log 2>&1; rc=$?
  if [ $tag = gemma4-31b ] && [ -f $C/flora_segments.jsonl ]; then $H/python $C/caption_segments.py $C/flora_segments.jsonl $C/flora_gemma.jsonl http://127.0.0.1:8000/v1 $name >> $C/caption.log 2>&1 || log "flora captions: FAILED"; fi
  stop; rm -rf $D
  [ $rc = 0 ] || { log "$tag: FAILED annotate"; continue; }
  $H/subtask-eval score --root $W --run $R --write-pairs >> $L 2>&1 || { log "$tag: FAILED score"; continue; }
  serve $HOME/bench2/models/Qwen3-32B-AWQ Qwen/Qwen3-32B-AWQ 8001 --max-model-len 8192 || { log "ABORT: judge server"; exit 1; }
  $H/subtask-eval judge --run $R --model Qwen/Qwen3-32B-AWQ --base-url http://127.0.0.1:8001/v1 >> $L 2>&1; rc=$?; stop
  [ $rc = 0 ] || { log "$tag: FAILED judge"; continue; }
  $H/subtask-eval score --root $W --run $R >> $L 2>&1 && log "$tag: scored"
done
if [ -f $C/flora_gemma.jsonl ]; then R=$C/runs/flora-gemma
  $H/python -m subtask_eval.annotators.imported --format jsonl --src $C/flora_gemma.jsonl --root $W --out $R --name flora-gemma >> $L 2>&1
  $H/subtask-eval score --root $W --run $R --write-pairs >> $L 2>&1
  serve $HOME/bench2/models/Qwen3-32B-AWQ Qwen/Qwen3-32B-AWQ 8001 --max-model-len 8192 && { $H/subtask-eval judge --run $R --model Qwen/Qwen3-32B-AWQ --base-url http://127.0.0.1:8001/v1 >> $L 2>&1; stop; $H/subtask-eval score --root $W --run $R >> $L 2>&1 && log "flora-gemma: scored"; }
fi
log "c0-5090 done"
