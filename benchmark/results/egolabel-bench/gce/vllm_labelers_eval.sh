#!/usr/bin/env bash
# GCE a2-highgpu-4g (4x A100 40GB): Qwen3-VL-8B and Qwen3.6-27B in the three remaining cells.
# GPU0 judge, GPU1 8B, GPU2+3 27B (TP=2). Same settings as vllm_labelers_eval.sbatch otherwise.
# Repo expected at $W/repo. Stops the VM when done (not delete).
set -uo pipefail
trap 'kill ${PIDS[@]} 2>/dev/null; echo "GCE|exit, VM stops in 15 min"; sudo shutdown -h +15' EXIT
PIDS=()
W=/data/bench
export W HF_HOME=$W/hf HF_HUB_DISABLE_XET=0
cd "$W/repo"
LOG=$W/runs/gce_run.log
mkdir -p $W/runs
exec > >(tee -a "$LOG") 2>&1
echo "GCE|$(date '+%F %T')|setup start"
bash benchmark/vm/setup.sh || { echo "GCE|setup FAILED"; exit 1; }
[ -f $W/data/fineart100/manifest.json ] || $W/.venv/bin/python -m benchmark.fineart_prepare --root $W/data/fineart100 \
  || { echo "GCE|fineart prepare FAILED"; exit 1; }
echo "GCE|fineart $(python3 -c "import json;m=json.load(open('$W/data/fineart100/manifest.json'));print({k:v for k,v in m.items() if not isinstance(v,(list,dict))})")"
HF=$W/.venv-vllm/bin/hf
dl() { [ -f "$W/models/$(basename $1)/.done" ] || { $HF download "$1" --revision "$2" --local-dir "$W/models/$(basename $1)" >/dev/null && touch "$W/models/$(basename $1)/.done"; }; }
dl Qwen/Qwen3-VL-8B-Instruct 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b & D1=$!
dl Qwen/Qwen3.6-27B 1cda14dd71a3f47115850eb790f416f165da1cb5 & D2=$!
while [ ! -f $W/models/Qwen3-32B-AWQ/.done ]; do sleep 20; pgrep -f "[d]ownload Qwen/Qwen3-32B-AWQ" >/dev/null || break; done
wait $D1 $D2
for m in Qwen3-32B-AWQ Qwen3-VL-8B-Instruct Qwen3.6-27B; do [ -f $W/models/$m/.done ] || { echo "GCE|download FAILED $m"; exit 1; }; done
echo "GCE|$(date '+%F %T')|models ready; $(du -sh $W/models | cut -f1)"

export HF_HUB_OFFLINE=1
BASE=$W/runs/egolabel-bench; mkdir -p $BASE/logs
PY_VLLM=$W/.venv-vllm/bin/python; HPY=$W/.venv/bin/python
PIDS=()
start_server() {   # gpus model port served kind tp
  local extra=(--max-model-len 4096 --max-num-seqs 64)
  [ "$5" = vl ] && extra=(--max-model-len 16384 --limit-mm-per-prompt '{"image": 8}' --max-num-seqs 16)
  CUDA_VISIBLE_DEVICES="$1" nohup $PY_VLLM -m vllm.entrypoints.cli.main serve "$W/models/$2" \
    --served-model-name "$4" --host 127.0.0.1 --port "$3" --tensor-parallel-size "$6" \
    --gpu-memory-utilization 0.90 --dtype auto "${extra[@]}" > $BASE/logs/vllm-$3.log 2>&1 &
  PIDS+=($!)
}
wait_ready() { for _ in $(seq 180); do sleep 10; curl -sf http://127.0.0.1:$1/v1/models >/dev/null && { echo "SERVE|ready :$1"; return 0; }; done; echo "SERVE|FAILED :$1"; return 1; }
start_server 0   Qwen3-32B-AWQ        8001 Qwen/Qwen3-32B-AWQ        text 1
start_server 1   Qwen3-VL-8B-Instruct 8000 Qwen/Qwen3-VL-8B-Instruct vl   1
start_server 2,3 Qwen3.6-27B          8002 Qwen/Qwen3.6-27B          vl   2
wait_ready 8001 || exit 1

run_labeler() {   # name port model
  local name=$1 port=$2 model=$3 rc=0
  wait_ready $port || { echo "EVAL|$name|server FAILED"; return 1; }
  for cell in "wgo $W/data/wgo notask none episode" "fineart100 $W/data/fineart100 task given task" "fineart100 $W/data/fineart100 notask none task"; do
    set -- $cell; local ts=$1 root=$2 mode=$3 tm=$4 cl=$5
    local out=$BASE/$ts/$mode/$name; mkdir -p $out; local t0=$(date +%s)
    $HPY -m benchmark.label --root $root --out $out/preds.jsonl --task-mode $tm \
      --base-url http://127.0.0.1:$port/v1 --model $model > $out/label.log 2>&1 || { echo "EVAL|$name $ts/$mode|label FAILED"; rc=1; continue; }
    echo "EVAL|$(date '+%F %T')|$name $ts/$mode|label done in $(( $(date +%s) - t0 )) s; $(tail -1 $out/label.log)"
    $HPY -m benchmark.judge --preds $out/preds.jsonl --root $root --out $out/judged.jsonl \
      --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ --cache $W/runs/judge_cache.jsonl \
      > $out/judge.log 2>&1 || { echo "EVAL|$name $ts/$mode|judge FAILED"; rc=1; continue; }
    $HPY -m benchmark.score --root $root --judged $out/judged.jsonl --preds $out/preds.jsonl --cluster $cl --out $out/score.json > $out/score.txt
    echo "EVAL|$(date '+%F %T')|$name $ts/$mode|ok $(tail -1 $out/score.txt)"
  done
  return $rc
}
run_labeler qwen3vl8b 8000 Qwen/Qwen3-VL-8B-Instruct & L1=$!
run_labeler teacher-qwen36-27b 8002 Qwen/Qwen3.6-27B & L2=$!
rc=0; wait $L1 || rc=1; wait $L2 || rc=1
nvidia-smi --query-gpu=name --format=csv,noheader | head -1
echo "GCE|$(date '+%F %T')|done rc=$rc"
tar czf $W/runs/egolabel-bench-gce.tgz -C $W/runs egolabel-bench
kill ${PIDS[@]} 2>/dev/null

