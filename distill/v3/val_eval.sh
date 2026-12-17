#!/usr/bin/env bash
# distill-v3: label val (1,600 segments) in both task modes with each adapter, then judge and score.
# Runs on the RTX 5090 VM (VM-1). Usage:
#   bash distill/v3/val_eval.sh <out_dir> <name>=<adapter_dir> ...
# For each name writes <out_dir>/preds_<name>_{task,notask}.jsonl, judged_*, score_*. Adapters without
# vision LoRA are served together as LoRA modules; a vision-LoRA adapter is merged into the base first
# and served alone. Existing judged files are kept, so a rerun only does what is missing.
# SERVE_ARGS: extra vLLM flags for every server (e.g. --tensor-parallel-size 4 for a 27B base).
# FORCE_MERGE=1: merge every adapter into the base and serve it alone (for bases whose LoRA serving vLLM does not support).
set -euo pipefail
V=${V:-$HOME/v3}; REPO=${REPO:-$V/repo}; PY=${PY:-$HOME/bv2/.venv-vllm/bin/python}; VLLM=${VLLM:-$HOME/bv2/.venv-vllm/bin/vllm}
BASE=${BASE:-$V/models/Qwen3-VL-4B-Instruct}; JUDGE=${JUDGE:-$HOME/bv2/models/Qwen3-32B-AWQ}
ROOT=$V/eval_val; FR=$V/val_frames
OUT=$1; shift; mkdir -p "$OUT" $V/logs $V/merged
cd "$REPO"; export PYTHONPATH=$REPO

[ -f $ROOT/segments.jsonl ] || $PY distill/sft/build_eval_root.py --val $V/val/val_hdepic.jsonl \
    $V/val/val_robointer.jsonl $V/val/val_galaxea.jsonl --out-root $ROOT

serve() {   # serve <log> <model> [args]: start vLLM on 8000 and wait
    local log=$1; shift
    $VLLM serve "$@" --port 8000 --host 127.0.0.1 --max-model-len 8192 --limit-mm-per-prompt '{"image": 5}' \
        --gpu-memory-utilization 0.85 ${SERVE_ARGS:-} > "$log" 2>&1 & echo $! > $V/logs/serve.pid
    until curl -sf localhost:8000/v1/models >/dev/null; do
        kill -0 "$(cat $V/logs/serve.pid)" 2>/dev/null || { echo "VAL|server died, see $log"; exit 1; }; sleep 10; done
}
stop() { kill "$(cat $V/logs/serve.pid)" 2>/dev/null || true; while curl -sf localhost:8000/v1/models >/dev/null; do sleep 5; done; sleep 5; }
label() {   # label <served name> <name>
    for m in task notask; do
        local mode=given; [ $m = notask ] && mode=none
        [ -s "$OUT/judged_$2_$m.jsonl" ] && continue
        $PY -m benchmark.label --root $ROOT --frames-root $FR --model "$1" --task-mode $mode \
            --out "$OUT/preds_$2_$m.jsonl" --workers 16
    done
}

# A name with the adapter `none` labels with the base model (zero-shot).
LORA=(); MERGE=(); BASE_NAMES=()
for kv in "$@"; do
    name=${kv%%=*}; dir=${kv#*=}
    [ "$dir" = none ] && { BASE_NAMES+=("$name"); continue; }
    n=$($PY distill/v3/merge_adapter.py --base $BASE --adapter "$dir" --out /dev/null --check-only | sed 's/MERGE|vision_lora=//')
    if [ "$n" = 0 ] && [ "${FORCE_MERGE:-0}" != 1 ]; then LORA+=("$name=$dir"); else MERGE+=("$name=$dir"); fi
done

if [ ${#LORA[@]} -gt 0 ] || [ ${#BASE_NAMES[@]} -gt 0 ]; then
    if [ ${#LORA[@]} -gt 0 ]; then
        serve $V/logs/val_lora.log $BASE --served-model-name base --enable-lora --max-lora-rank 16 --max-loras 4 --lora-modules "${LORA[@]}"
    else
        serve $V/logs/val_lora.log $BASE --served-model-name base
    fi
    for n in "${BASE_NAMES[@]}"; do label base "$n"; done
    for kv in "${LORA[@]}"; do label "${kv%%=*}" "${kv%%=*}"; done
    stop
fi
for kv in "${MERGE[@]}"; do
    name=${kv%%=*}; M=$V/merged/$name
    [ -f $M/merged_from.json ] || $PY distill/v3/merge_adapter.py --base $BASE --adapter "${kv#*=}" --out $M
    serve $V/logs/val_$name.log $M --served-model-name "$name"
    label "$name" "$name"; stop
    rm -rf $M
done

# Judge every preds file against the original labels, then score.
serve $V/logs/judge.log $JUDGE --served-model-name judge --max-model-len 4096
for P in "$OUT"/preds_*.jsonl; do
    b=$(basename "$P" .jsonl); b=${b#preds_}
    [ -s "$OUT/judged_$b.jsonl" ] && continue
    $PY -m benchmark.judge --root $ROOT --preds "$P" --out "$OUT/judged_$b.jsonl.tmp" --cache $V/judge_cache.jsonl \
        --base-url http://127.0.0.1:8000/v1 --model judge && mv "$OUT/judged_$b.jsonl.tmp" "$OUT/judged_$b.jsonl"
    $PY -m benchmark.score --root $ROOT --judged "$OUT/judged_$b.jsonl" --preds "$P" --out "$OUT/score_$b.json"
done
stop
echo "VAL|done $OUT"
