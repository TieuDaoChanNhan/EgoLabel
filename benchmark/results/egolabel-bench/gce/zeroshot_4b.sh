#!/usr/bin/env bash
# GCE a2-highgpu-1g (1x A100 40GB), startup script: four ~4B labelers zero-shot in all four cells.
# Labelers one after another on the GPU, then the judge. Same settings as the committed runs: prompt
# egoant_raw, 5 frames, greedy, judge Qwen/Qwen3-32B-AWQ on vLLM 0.34.0. A labeler that vLLM 0.34.0
# cannot serve is retried on the newest vLLM in its own venv (labeling only; the judge stays on 0.34.0).
# Code: metadata CODE_URL (gs:// tarball of the repo's benchmark/). Results stay on the VM in
# /data/bench/runs/zeroshot-4b.tgz; the VM shuts down 30 min after the job ends (fetch them before).
set -uo pipefail
meta() { curl -sf -H "Metadata-Flavor: Google" "http://metadata.google.internal/computeMetadata/v1/instance/attributes/$1"; }
W=/data/bench; mkdir -p $W/repo $W/runs; LOG=$W/runs/job.log
exec > >(tee -a "$LOG") 2>&1
[ -f $W/runs/.job_done ] && { echo "ZS|already done"; exit 0; }
trap 'echo "ZS|exit, VM stops in 30 min"; sudo shutdown -h +30' EXIT
echo "ZS|$(date '+%F %T')|start"
cd $W/repo && gcloud storage cp "$(meta CODE_URL)" /tmp/code.tgz && tar xzf /tmp/code.tgz -C $W/repo || { echo "ZS|code FAILED"; exit 1; }
export W HF_HOME=$W/hf
W=$W bash benchmark/vm/setup.sh || { echo "ZS|setup FAILED"; exit 1; }
[ -f $W/data/fineart100/manifest.json ] || $W/.venv/bin/python -m benchmark.fineart_prepare --root $W/data/fineart100 \
  || { echo "ZS|fineart prepare FAILED"; exit 1; }
echo "ZS|$(date '+%F %T')|data: wgo $(wc -l < $W/data/wgo/segments.jsonl), fineart $(wc -l < $W/data/fineart100/segments.jsonl)"

# name | repo | revision | extra serve flags
MODELS=(
  "qwen35-4b|Qwen/Qwen3.5-4B|851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a|"
  "internvl35-4b|OpenGVLab/InternVL3_5-4B|481f6e32467eab4e922ccd7fd6cf420441a62331|--trust-remote-code"
  "gemma4-e4b|google/gemma-4-E4B-it|4ecc2ba63bcac23ba4a767fc87025b1450f84c9c|"
  "molmo2-4b|allenai/Molmo2-4B|042abfa7a38879a376cec03d949eff0aefaa0600|--trust-remote-code"
)
HF=$W/.venv-vllm/bin/hf
for m in "${MODELS[@]}"; do IFS='|' read -r n repo rev _ <<< "$m"
  [ -f $W/models/$n/.done ] || { $HF download $repo --revision $rev --local-dir $W/models/$n >/dev/null && touch $W/models/$n/.done; } \
    || echo "ZS|download FAILED $n"
done
while [ ! -f $W/models/Qwen3-32B-AWQ/.done ]; do sleep 20; pgrep -f "[d]ownload Qwen/Qwen3-32B-AWQ" >/dev/null || break; done
[ -f $W/models/Qwen3-32B-AWQ/.done ] || { echo "ZS|judge download FAILED"; exit 1; }
echo "ZS|$(date '+%F %T')|models ready; $(du -sh $W/models | cut -f1)"
export HF_HUB_OFFLINE=1

OUT=$W/runs/zeroshot-4b; mkdir -p $OUT/logs; HPY=$W/.venv/bin/python
CELLS=("wgo task given episode" "wgo notask none episode" "fineart100 task given task" "fineart100 notask none task")
NEWV=0
serve() {   # venv-python model-dir served-name port kind extra...
  local py=$1 dir=$2 name=$3 port=$4 kind=$5; shift 5
  local ex=(--max-model-len 4096 --max-num-seqs 64)
  [ "$kind" = vl ] && ex=(--max-model-len 16384 --limit-mm-per-prompt '{"image": 8}' --max-num-seqs 16)
  nohup $py -m vllm.entrypoints.cli.main serve "$dir" --served-model-name "$name" --host 127.0.0.1 --port $port \
    --gpu-memory-utilization 0.90 --dtype auto "${ex[@]}" "$@" > $OUT/logs/vllm-${name////_}-$port.log 2>&1 &
  SPID=$!
  for _ in $(seq 120); do sleep 10; curl -sf http://127.0.0.1:$port/v1/models >/dev/null && return 0
    kill -0 $SPID 2>/dev/null || return 1; done; return 1
}
stop() { pkill -P $SPID 2>/dev/null; kill $SPID 2>/dev/null; sleep 20; }   # the server and its workers, by PID
label_all() {   # name served-name port
  for c in "${CELLS[@]}"; do set -- $c; local o=$OUT/$1/$2/$N; mkdir -p $o
    $HPY -m benchmark.label --root $W/data/$1 --out $o/preds.jsonl --task-mode $3 --base-url http://127.0.0.1:8000/v1 \
      --model $N > $o/label.log 2>&1
    echo "ZS|$(date '+%F %T')|$N $1/$2 $(tail -1 $o/label.log)"
  done
}
for m in "${MODELS[@]}"; do IFS='|' read -r N repo rev extra <<< "$m"
  [ -f $W/models/$N/.done ] || continue
  if serve $W/.venv-vllm/bin/python $W/models/$N $N 8000 vl $extra; then
    echo "ZS|$(date '+%F %T')|$N served on vLLM 0.34.0"; label_all; stop
  else
    stop; echo "ZS|$N: vLLM 0.34.0 failed ($(grep -m1 -E 'Error|error' $OUT/logs/vllm-$N-8000.log | cut -c1-200)); trying the newest vLLM"
    if [ $NEWV = 0 ]; then
      $W/.venv/bin/uv venv -q --seed --python 3.12 $W/.venv-vllm-new && \
        $W/.venv/bin/uv pip install -q --python $W/.venv-vllm-new/bin/python vllm --torch-backend=auto && NEWV=1
      echo "ZS|newest vLLM $($W/.venv-vllm-new/bin/python -c 'import vllm; print(vllm.__version__)' 2>&1 | tail -1)"
    fi
    if [ $NEWV = 1 ] && serve $W/.venv-vllm-new/bin/python $W/models/$N $N 8000 vl $extra; then
      echo "ZS|$(date '+%F %T')|$N served on newest vLLM"; echo "$N newest" >> $OUT/vllm_used.txt; label_all; stop
    else stop; echo "ZS|$N FAILED on both vLLM versions; skipped"; fi
  fi
done

serve $W/.venv-vllm/bin/python $W/models/Qwen3-32B-AWQ Qwen/Qwen3-32B-AWQ 8001 text || { echo "ZS|judge server FAILED"; exit 1; }
for m in "${MODELS[@]}"; do IFS='|' read -r N _ _ _ <<< "$m"
  for c in "${CELLS[@]}"; do set -- $c; local_o=$OUT/$1/$2/$N
    [ -s $local_o/preds.jsonl ] || continue
    $HPY -m benchmark.judge --preds $local_o/preds.jsonl --root $W/data/$1 --out $local_o/judged.jsonl \
      --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ --cache $W/runs/judge_cache.jsonl > $local_o/judge.log 2>&1
    $HPY -m benchmark.score --root $W/data/$1 --judged $local_o/judged.jsonl --preds $local_o/preds.jsonl --cluster $4 \
      --out $local_o/score.json > $local_o/score.txt
    echo "ZS|$(date '+%F %T')|$N $1/$2 $(tail -1 $local_o/score.txt)"
  done
done
stop
$W/.venv-vllm/bin/python -c "import vllm; print('ZS|judge vllm', vllm.__version__)"
tar czf $W/runs/zeroshot-4b.tgz -C $W/runs zeroshot-4b
touch $W/runs/.job_done
echo "ZS|$(date '+%F %T')|done"
