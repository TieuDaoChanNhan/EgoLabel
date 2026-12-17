#!/usr/bin/env bash
# EgoLabel-Bench: FLORA (nvidia/flora-captioner, bf16 with FP32 Gated DeltaNet params, served by serve_hf.py)
# in the three cells that the earlier WGO run (results/zeroshot-flora, task given) does not cover:
# WGO-Bench without task, FineART-100 with task, FineART-100 without task.
# Same server settings as results/zeroshot-flora/slurm/flora_full_run.sbatch.
# GPU0: FLORA; GPU1: the judge. Each cell is judged on GPU1 while the next one is labeled on GPU0.
# Resumable: label.py and judge.py skip finished rows, so a resubmission continues where it stopped.
#
# Needs in $W/env.sh: REPO, RUNS_DIR, MODELS_DIR, PY_VLLM, HARNESS_PY, WGO_ROOT, and FA_ROOT
# (the FineART-100 root written by benchmark.fineart_prepare on a node with internet access).
#SBATCH -p <partition>
#SBATCH -N 1
#SBATCH --time=10:00:00
#SBATCH --account=<budget>
#SBATCH --job-name=egolabel-bench-flora
#SBATCH --output=%x-%j.log
set -uo pipefail

source "$W/env.sh"
export HF_HUB_OFFLINE=1
cd "$REPO"
BASE="$RUNS_DIR/egolabel-bench"
mkdir -p "$BASE/logs"

CUDA_VISIBLE_DEVICES=0 nohup "$PY_VLLM" -m benchmark.serve_hf --model-dir "$MODELS_DIR/flora-captioner" \
  --served-model-name nvidia/flora-captioner --host 127.0.0.1 --port 8010 --stop-at-newline \
  > "$BASE/logs/serve_hf-$SLURM_JOB_ID.log" 2>&1 &
FPID=$!
CUDA_VISIBLE_DEVICES=1 nohup "$PY_VLLM" -m vllm.entrypoints.cli.main serve "$MODELS_DIR/Qwen3-32B-AWQ" \
  --served-model-name Qwen/Qwen3-32B-AWQ --host 127.0.0.1 --port 8001 \
  --max-model-len 4096 --gpu-memory-utilization 0.90 --dtype auto \
  > "$BASE/logs/vllm-judge-$SLURM_JOB_ID.log" 2>&1 &
JPID=$!
trap 'kill $FPID $JPID 2>/dev/null' EXIT

wait_ready() {
  local name="$1" port="$2" pid="$3"
  for _ in $(seq 180); do
    sleep 10
    curl -sf "http://127.0.0.1:${port}/v1/models" >/dev/null 2>&1 && { echo "SERVE|ready $name"; return 0; }
    kill -0 "$pid" 2>/dev/null || { echo "SERVE|$name process died"; return 1; }
  done
  echo "SERVE|FAILED $name"; return 1
}
wait_ready flora 8010 "$FPID" || exit 1
wait_ready judge 8001 "$JPID" || exit 1

judge_and_score() {   # testset root mode out cluster
  local ts="$1" root="$2" mode="$3" out="$4" cluster="$5"
  "$HARNESS_PY" -m benchmark.judge --preds "$out/preds.jsonl" --root "$root" --out "$out/judged.jsonl" \
    --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ --cache "$RUNS_DIR/judge_cache.jsonl" \
    > "$out/judge.log" 2>&1 || { echo "EVAL|$ts/$mode|judge FAILED"; return 1; }
  "$HARNESS_PY" -m benchmark.score --root "$root" --judged "$out/judged.jsonl" --preds "$out/preds.jsonl" \
    --cluster "$cluster" --out "$out/score.json" | tee "$out/score.txt"
  echo "EVAL|$ts/$mode|ok"
}

JOBS=()
for cell in "wgo $WGO_ROOT notask none episode" "fineart100 $FA_ROOT task given task" "fineart100 $FA_ROOT notask none task"; do
  set -- $cell
  ts=$1; root=$2; mode=$3; tm=$4; cluster=$5
  out="$BASE/$ts/$mode/flora"; mkdir -p "$out"
  echo "EVAL|$(date '+%F %T')|$ts/$mode|label start"
  t0=$(date +%s)
  "$HARNESS_PY" -m benchmark.label --root "$root" --out "$out/preds.jsonl" --task-mode "$tm" \
    --base-url http://127.0.0.1:8010/v1 --model nvidia/flora-captioner --workers 1 \
    > "$out/label.log" 2>&1 || { echo "EVAL|$ts/$mode|label FAILED"; tail -5 "$out/label.log"; exit 1; }
  echo "EVAL|$(date '+%F %T')|$ts/$mode|label done in $(( $(date +%s) - t0 )) s; $(tail -1 "$out/label.log")"
  judge_and_score "$ts" "$root" "$mode" "$out" "$cluster" &
  JOBS+=($!)
done
kill "$FPID" 2>/dev/null
rc=0; for j in "${JOBS[@]}"; do wait "$j" || rc=1; done
echo "RUN|flora egolabel-bench done rc=$rc"
exit $rc
