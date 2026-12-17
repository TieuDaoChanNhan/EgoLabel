#!/usr/bin/env bash
# Labeling speed of the final cleaned labeler vs Qwen3.5-4B on one GPU: same vLLM (0.34.0), same server flags,
# the 743 WGO-Bench segments with the task given, the bench prompt and 5 frames. Each model is served, warmed
# up on 20 segments, then timed on the whole set; prompt and generated tokens come from vLLM's /metrics.
# Run from the repo root (results in distill/v3/results/speed/ came from one RTX 5090):
#   WGO=<wgo_prepare root> ADAPTER=<adapter dir> BASE4B=<Qwen3-VL-4B-Instruct dir> Q35=<Qwen3.5-4B dir> \
#     VLLM=<vllm binary> PY=<python with the benchmark deps> bash distill/v3/speed.sh
set -uo pipefail
V=${VLLM:-vllm}; PY=${PY:-python}; O=${OUT:-speed}; mkdir -p $O; WGO=${WGO:?wgo root}
A=${ADAPTER:?final cleaned adapter, HF stage2-grpo/runs/cleaned-ds-s1/adapter_step480}
metric() { curl -s http://127.0.0.1:8000/metrics | awk -v k="$1" '$1 ~ "^"k"(\\{|$)" {s+=$2} END {printf "%d", s}'; }
run() {   # name model-dir served-name extra-flags...
  local n=$1 dir=$2 sv=$3; shift 3
  nohup $V serve $dir --served-model-name $sv --host 127.0.0.1 --port 8000 --max-model-len 16384 \
    --limit-mm-per-prompt '{"image": 8}' --max-num-seqs 16 --gpu-memory-utilization 0.90 "$@" > $O/vllm-$n.log 2>&1 &
  local sp=$!
  for _ in $(seq 120); do sleep 5; curl -sf http://127.0.0.1:8000/v1/models >/dev/null && break; done
  local model=$sv; [ $n = ours ] && model=v3-final
  $PY -m benchmark.label --root $WGO --out $O/warm-$n.jsonl --limit 20 --task-mode given --model $model > /dev/null 2>&1
  rm -f $O/$n.preds.jsonl
  local g0=$(metric vllm:generation_tokens_total) p0=$(metric vllm:prompt_tokens_total) t0=$(date +%s.%N)
  $PY -m benchmark.label --root $WGO --out $O/$n.preds.jsonl --task-mode given --model $model > $O/$n.label.log 2>&1
  local t1=$(date +%s.%N) g1=$(metric vllm:generation_tokens_total) p1=$(metric vllm:prompt_tokens_total)
  python3 - "$n" "$t0" "$t1" "$g0" "$g1" "$p0" "$p1" "$O/$n.preds.jsonl" <<'P'
import sys, json
n, t0, t1, g0, g1, p0, p1, f = sys.argv[1], *map(float, sys.argv[2:8]), sys.argv[8]
rows = [json.loads(l) for l in open(f)]; k = len(rows); dt = t1 - t0
r = {"model": n, "segments": k, "failed": sum(bool(x.get("failed")) for x in rows), "seconds": round(dt, 1),
     "segments_per_s": round(k / dt, 3), "gen_tokens_per_segment": round((g1 - g0) / k, 1),
     "prompt_tokens_per_segment": round((p1 - p0) / k, 1), "label_words": round(sum(len(x["label"].split()) for x in rows) / k, 1)}
print("SPEED|" + json.dumps(r)); json.dump(r, open(f.replace(".preds.jsonl", ".speed.json"), "w"))
P
  kill $sp; pkill -P $sp; sleep 20
}
run ours ${BASE4B:?Qwen3-VL-4B-Instruct dir} Qwen/Qwen3-VL-4B-Instruct --enable-lora --max-lora-rank 16 --lora-modules v3-final=$A
run qwen35 ${Q35:?Qwen3.5-4B dir} Qwen/Qwen3.5-4B
echo "SPEED|done"
