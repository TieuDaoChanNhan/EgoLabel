#!/usr/bin/env bash
# Judge prediction files against the original labels with Qwen3-32B-AWQ, then score them.
# Usage: bash distill/vm/jobs/judge.sh <eval_root> <preds.jsonl>...
# Writes judged_<name>.jsonl and score_<name>.json next to each preds_<name>.jsonl (or
# <preds>.judged.jsonl / .score.json for other names). The judge cache is shared in the bucket.
source "$(dirname "$0")/common.sh"
cd "$REPO"
ROOT=$1; shift
CACHE=$W/judge_cache/judge_cache.jsonl
mkdir -p "$(dirname $CACHE)"
sync_down judge_cache || true
UTIL=$(mem_util 31000)
serve_start 8001 $W/logs/judge_server.log "$JUDGE" --revision "$JUDGE_REV" \
    --gpu-memory-utilization "$UTIL" --max-model-len 4096
for P in "$@"; do
    d=$(dirname "$P"); b=$(basename "$P" .jsonl)
    name=${b#preds_}
    if [ "$name" = "$b" ]; then J=$d/$b.judged.jsonl; SC=$d/$b.score.json; else J=$d/judged_$name.jsonl; SC=$d/score_$name.json; fi
    bg_sync_start "$(dirname $CACHE)" 900
    $PY -m benchmark.judge --root "$ROOT" --preds "$P" --out "$J" --cache "$CACHE" \
        --base-url http://127.0.0.1:8001/v1 --model "$JUDGE"
    bg_sync_stop
    $PY -m benchmark.score --root "$ROOT" --judged "$J" --preds "$P" --out "$SC"
done
serve_stop 8001
sync_up "$(dirname $CACHE)"
echo "JUDGE|done"
