#!/usr/bin/env bash
# Startup script of a GCP VM: Flora-Captioner with its native input (flora_native.py, NVIDIA's batch_utils) on the
# EgoLabel-Bench cells WGO no-task, FineART-100 task and FineART-100 no-task. One model copy per pair of GPUs, episodes
# split across the copies. Runs again at every boot (spot VMs) and resumes by episode. Writes preds to the bucket.
set -uo pipefail
md() { curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1" || true; }
B=$(md BUCKET); W=/opt/flora; mkdir -p $W/logs; exec >>$W/logs/job.log 2>&1
export HOME=/root HF_HOME=$W/hf FLORA_MODEL_CACHE=$W/flora_full PIP_DISABLE_PIP_VERSION_CHECK=1
log() { echo "FL|$(date -u +%FT%TZ)|$*"; }
finish() { log "finish $1"; gcloud storage cp $W/logs/job.log "$B/logs/$(hostname)-$(date -u +%s).log" >/dev/null 2>&1; [ "$(md KEEP)" = 1 ] || shutdown -h now; exit 0; }
REV=95afc201c57aef375f158a8f9b8a1c355519088b
log "boot"
if [ ! -f $W/.env_ok ]; then
  apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq python3-venv >/dev/null
  python3 -m venv $W/.boot && $W/.boot/bin/pip install -q -U pip uv
  $W/.boot/bin/uv venv -q --seed --python 3.12 $W/.venv
  $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 \
    && $W/.boot/bin/uv pip install -q --python $W/.venv/bin/python huggingface_hub==1.33.0 transformers==5.22.1 peft==0.18.1 \
       accelerate==1.15.0 safetensors==0.8.0 av==16.0.1 "numpy<3" "Pillow>=11,<13" || finish "env install failed"
  $W/.venv/bin/python -c "import torch, transformers; print('FL|env', torch.__version__, transformers.__version__, torch.cuda.device_count())"
  touch $W/.env_ok
fi
PY=$W/.venv/bin/python
gcloud storage cp "$B/code/flora_native.py" $W/flora_native.py >/dev/null || finish "no code"
if [ ! -f $W/.data_ok ]; then   # the benchmark's own prepare scripts, pinned revisions; checked against the md5 of the reference copies
  $W/.boot/bin/uv pip install -q --python $PY pandas pyarrow requests || finish "prepare deps failed"
  mkdir -p $W/pkg && gcloud storage cp "$B/code/bench_pkg.tar" $W/pkg/ >/dev/null && tar xf $W/pkg/bench_pkg.tar -C $W/pkg || finish "no benchmark code"
  ( cd $W/pkg && $PY -m benchmark.wgo_prepare --root $W/wgo && $PY -m benchmark.fineart_prepare --root $W/fineart100 ) > $W/logs/prepare.log 2>&1 || finish "prepare failed"
  for ts in wgo fineart100; do
    want=$(md MD5_$ts); got=$(md5sum $W/$ts/segments.jsonl | cut -d' ' -f1)
    [ "$want" = "$got" ] || finish "$ts segments differ from the reference ($got vs $want)"
  done
  touch $W/.data_ok
fi
[ -f $W/flora_hf/config.json ] || $PY -c "import sys; from huggingface_hub import snapshot_download as s; s('nvidia/Flora-Captioner', revision='$REV', local_dir='$W/flora_hf', ignore_patterns=['*.safetensors'])" || finish "flora code download failed"
log "data: wgo $(wc -l < $W/wgo/segments.jsonl) fineart $(wc -l < $W/fineart100/segments.jsonl) segments"
NG=$(nvidia-smi -L | wc -l); GPR=${GPR:-$(md GPR)}; GPR=${GPR:-2}; NS=$((NG / GPR))
# shard roots: the same segments.jsonl split by episode, videos linked
for ts in wgo fineart100; do for k in $(seq 0 $((NS - 1))); do
  R=$W/shards/$ts/$k; mkdir -p $R; ln -sfn $W/$ts/videos $R/videos
  $PY - $W/$ts/segments.jsonl $R/segments.jsonl $k $NS <<'PY'
import json, sys, zlib
src, dst, k, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
eps = sorted({json.loads(l)["episode_id"] for l in open(src)})
mine = {e for i, e in enumerate(eps) if i % n == k}
with open(dst, "w") as f:
    f.writelines(l for l in open(src) if json.loads(l)["episode_id"] in mine)
PY
done; done
# the full-precision weights once, before the shards start (each shard would otherwise download them)
$PY -c "import sys; sys.path.insert(0, '$W/flora_hf'); from batch_utils import models; models.snapshot('captioner')" >> $W/logs/download.log 2>&1 || finish "weights download failed"
log "weights ready, $NS shards of $GPR GPUs"
( while true; do sleep 600; gcloud storage rsync -r $W/out "$B/out" >/dev/null 2>&1; done ) & SYNC=$!
for k in $(seq 0 $((NS - 1))); do
  ( GPUS=$(seq -s, $((k * GPR)) $((k * GPR + GPR - 1)))
    for cell in "wgo notask" "fineart100 task" "fineart100 notask"; do
      set -- $cell; OUT=$W/out/$1/$2/shard$k.jsonl; mkdir -p $(dirname $OUT)
      CUDA_VISIBLE_DEVICES=$GPUS $PY $W/flora_native.py --root $W/shards/$1/$k --out $OUT --flora-dir $W/flora_hf --mode full \
        $([ $2 = notask ] && echo --no-task) > $W/logs/shard${k}_$1_$2.log 2>&1
      echo "FL|$(date -u +%FT%TZ)|shard $k $1 $2 rc=$? $(wc -l < $OUT) segments"
    done ) &
done
wait $(jobs -p | grep -v "^$SYNC$")
kill $SYNC; gcloud storage rsync -r $W/out "$B/out" >/dev/null
finish "all cells done"
