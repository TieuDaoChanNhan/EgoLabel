#!/usr/bin/env bash
# EgoLabel-Bench: the teacher Qwen3.6-27B (bf16) and Qwen3-VL-8B-Instruct in the three cells that the
# earlier WGO runs (results/zeroshot-v1, task given) do not cover: WGO-Bench without task,
# FineART-100 with task, FineART-100 without task. Server settings as in
# results/zeroshot-v1/slurm/zeroshot_full.sbatch.
# GPU0: judge; GPU1: Qwen3-VL-8B; GPU2: Qwen3.6-27B. The two labelers run in parallel; each judges a
# cell as soon as it is labeled. Resumable: a resubmission continues where it stopped.
#
# Needs in $W/env.sh: REPO, RUNS_DIR, MODELS_DIR, PY_VLLM, HARNESS_PY, WGO_ROOT, FA_ROOT.
#SBATCH -p <partition>
#SBATCH -N 1
#SBATCH --time=08:00:00
#SBATCH --account=<budget>
#SBATCH --job-name=egolabel-bench-vllm
#SBATCH --output=%x-%j.log
set -uo pipefail

source "$W/env.sh"
export HF_HUB_OFFLINE=1
cd "$REPO"
BASE="$RUNS_DIR/egolabel-bench"
mkdir -p "$BASE/logs"
PIDS=()
trap 'kill ${PIDS[@]} 2>/dev/null' EXIT

start_server() {   # gpu model_dir port served kind
  local gpu="$1" dir="$2" port="$3" served="$4" kind="$5"
  local extra=(--max-model-len 4096 --max-num-seqs 64)
  [ "$kind" = vl ] && extra=(--max-model-len 16384 --limit-mm-per-prompt '{"image": 8}' --max-num-seqs 16)
  CUDA_VISIBLE_DEVICES="$gpu" nohup "$PY_VLLM" -m vllm.entrypoints.cli.main serve "$dir" \
    --served-model-name "$served" --host 127.0.0.1 --port "$port" \
    --gpu-memory-utilization 0.90 --dtype auto "${extra[@]}" \
    > "$BASE/logs/vllm-$port-$SLURM_JOB_ID.log" 2>&1 &
  PIDS+=($!)
}
wait_ready() {   # port
  for _ in $(seq 180); do
    sleep 10
    curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null 2>&1 && { echo "SERVE|ready :$1"; return 0; }
  done
  echo "SERVE|FAILED :$1"; return 1
}

start_server 0 "$MODELS_DIR/Qwen3-32B-AWQ"        8001 Qwen/Qwen3-32B-AWQ        text
start_server 1 "$MODELS_DIR/Qwen3-VL-8B-Instruct" 8000 Qwen/Qwen3-VL-8B-Instruct vl
start_server 2 "$MODELS_DIR/Qwen3.6-27B"          8002 Qwen/Qwen3.6-27B          vl
wait_ready 8001 || exit 1

run_labeler() {   # name port model
  local name="$1" port="$2" model="$3"
  wait_ready "$port" || { echo "EVAL|$name|server FAILED"; return 1; }
  local rc=0
  for cell in "wgo $WGO_ROOT notask none episode" "fineart100 $FA_ROOT task given task" "fineart100 $FA_ROOT notask none task"; do
    set -- $cell
    local ts=$1 root=$2 mode=$3 tm=$4 cluster=$5
    local out="$BASE/$ts/$mode/$name"; mkdir -p "$out"
    local t0=$(date +%s)
    "$HARNESS_PY" -m benchmark.label --root "$root" --out "$out/preds.jsonl" --task-mode "$tm" \
      --base-url "http://127.0.0.1:$port/v1" --model "$model" > "$out/label.log" 2>&1 \
      || { echo "EVAL|$name $ts/$mode|label FAILED"; rc=1; continue; }
    echo "EVAL|$(date '+%F %T')|$name $ts/$mode|label done in $(( $(date +%s) - t0 )) s; $(tail -1 "$out/label.log")"
    "$HARNESS_PY" -m benchmark.judge --preds "$out/preds.jsonl" --root "$root" --out "$out/judged.jsonl" \
      --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ --cache "$RUNS_DIR/judge_cache.jsonl" \
      > "$out/judge.log" 2>&1 || { echo "EVAL|$name $ts/$mode|judge FAILED"; rc=1; continue; }
    "$HARNESS_PY" -m benchmark.score --root "$root" --judged "$out/judged.jsonl" --preds "$out/preds.jsonl" \
      --cluster "$cluster" --out "$out/score.json" > "$out/score.txt"
    echo "EVAL|$name $ts/$mode|ok $(tail -1 "$out/score.txt")"
  done
  return $rc
}

run_labeler qwen3vl8b 8000 Qwen/Qwen3-VL-8B-Instruct & L1=$!
run_labeler teacher-qwen36-27b 8002 Qwen/Qwen3.6-27B & L2=$!
rc=0; wait $L1 || rc=1; wait $L2 || rc=1
echo "RUN|egolabel-bench vllm labelers done rc=$rc"
exit $rc
