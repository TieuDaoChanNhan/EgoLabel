#!/usr/bin/env bash
# GCE a2-highgpu-4g: FLORA (5 frames, serve_hf, bf16 + FP32 GDN params) in the three remaining cells.
# Two FLORA replicas, each spread over 2 A100 40GB: A (GPU0,1) labels FineART task; B (GPU2,3) labels
# WGO notask then FineART notask. Then the judge on GPU0 judges all three. Stops the VM on exit.
set -uo pipefail
PIDS=()
trap 'kill ${PIDS[@]} 2>/dev/null; echo "GCE|exit, VM stops in 15 min"; sudo shutdown -h +15' EXIT
W=/data/bench; export W HF_HOME=$W/hf
cd $W/repo
LOG=$W/runs/gce_flora.log; exec > >(tee -a $LOG) 2>&1
PYV=$W/.venv-vllm/bin/python; HPY=$W/.venv/bin/python
FDIR=$W/models/flora-captioner
echo "GCE|$(date '+%F %T')|flora start"
$W/.venv-vllm/bin/uv pip install -q --python $PYV accelerate
if [ ! -f $FDIR/.done ]; then
  $W/.venv-vllm/bin/hf download nvidia/flora-captioner --revision 669b3f4924b29212da609b292babddfef690f579 \
    --local-dir $FDIR >/dev/null && touch $FDIR/.done || { echo "GCE|flora download FAILED"; exit 1; }
fi
echo "GCE|$(date '+%F %T')|flora weights $(du -sh $FDIR | cut -f1)"
export HF_HUB_OFFLINE=1
BASE=$W/runs/egolabel-bench; mkdir -p $BASE/logs
serve() {  # gpus port
  CUDA_VISIBLE_DEVICES=$1 nohup $PYV -m benchmark.serve_hf --model-dir $FDIR --served-model-name nvidia/flora-captioner \
    --host 127.0.0.1 --port $2 --stop-at-newline --device-map auto > $BASE/logs/serve_hf-$2.log 2>&1 &
  PIDS+=($!)
}
wait_ready() { for _ in $(seq 180); do sleep 10; curl -sf http://127.0.0.1:$1/v1/models >/dev/null && { echo "SERVE|ready :$1"; return 0; }; done; echo "SERVE|FAILED :$1"; return 1; }
serve 0,1 8010; serve 2,3 8011
wait_ready 8010 || exit 1; wait_ready 8011 || exit 1
grep DTYPE $BASE/logs/serve_hf-8010.log | head -4
label() {  # port testset mode taskmode
  local root=$W/data/$2; [ $2 = wgo ] || root=$W/data/fineart100
  local out=$BASE/$2/$3/flora; mkdir -p $out; local t0=$(date +%s)
  $HPY -m benchmark.label --root $root --out $out/preds.jsonl --task-mode $4 \
    --base-url http://127.0.0.1:$1/v1 --model nvidia/flora-captioner --workers 1 > $out/label.log 2>&1 \
    || { echo "EVAL|$2/$3|label FAILED"; return 1; }
  echo "EVAL|$(date '+%F %T')|flora $2/$3|label done in $(( $(date +%s) - t0 )) s; $(tail -1 $out/label.log)"
}
label 8010 fineart100 task given & A=$!
( label 8011 wgo notask none; label 8011 fineart100 notask none ) & B=$!
rc=0; wait $A || rc=1; wait $B || rc=1
kill ${PIDS[@]} 2>/dev/null; sleep 20; PIDS=()
CUDA_VISIBLE_DEVICES=0 nohup $PYV -m vllm.entrypoints.cli.main serve $W/models/Qwen3-32B-AWQ --served-model-name Qwen/Qwen3-32B-AWQ \
  --host 127.0.0.1 --port 8001 --max-model-len 4096 --max-num-seqs 64 --gpu-memory-utilization 0.90 --dtype auto \
  > $BASE/logs/vllm-judge-flora.log 2>&1 &
PIDS+=($!)
wait_ready 8001 || exit 1
for cell in "wgo notask episode" "fineart100 task task" "fineart100 notask task"; do
  set -- $cell; root=$W/data/$1; out=$BASE/$1/$2/flora
  $HPY -m benchmark.judge --preds $out/preds.jsonl --root $root --out $out/judged.jsonl \
    --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ --cache $W/runs/judge_cache.jsonl > $out/judge.log 2>&1 \
    || { echo "EVAL|$1/$2|judge FAILED"; rc=1; continue; }
  $HPY -m benchmark.score --root $root --judged $out/judged.jsonl --preds $out/preds.jsonl --cluster $3 --out $out/score.json > $out/score.txt
  echo "EVAL|$(date '+%F %T')|flora $1/$2|ok $(grep -E 'pooled|subset avg' $out/score.txt | tr -s ' ' | paste -sd ';')"
done
echo "GCE|$(date '+%F %T')|flora done rc=$rc"
tar czf $W/runs/egolabel-bench-gce-flora.tgz -C $W/runs egolabel-bench
