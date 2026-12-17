#!/usr/bin/env bash
# One EgoLabel-Eval cell: label, judge and score one labeler on one test set in one task mode.
#   LABELER=<model id> NAME=<short name> TESTSET=wgo|fineart100 MODE=task|notask bash benchmark/vm/run_eval.sh
# Test data: $W/data/wgo (wgo_prepare) or $W/data/fineart100 (fineart_prepare).
# Outputs: $W/runs/egolabel-eval/$TESTSET/$MODE/$NAME/ with preds.jsonl, judged.jsonl, score.json, run.log.
# Rerunning the same command resumes: labelled segments and cached verdicts are not redone.
# Optional:
#   STAGES="label judge score" (default all three, in this order)
#   LABEL_URL=<url>  use a labeler server that is already running (serve_hf.py for Flora, a LoRA adapter)
#                    instead of starting LABELER with vLLM; it must be stopped before the judge stage
#   WORKERS=<n> (default 8; 1 for serve_hf.py), LIMIT=<n> (first n segments, smoke test),
#   REVISION=<commit> of the labeler
set -euo pipefail
W="${W:-/data/bench}"
LABELER="${LABELER:?set LABELER to the model name the server answers to}"
NAME="${NAME:?set NAME, one output folder per labeler}"
TESTSET="${TESTSET:?set TESTSET to wgo or fineart100}"
MODE="${MODE:?set MODE to task or notask}"
STAGES="${STAGES:-label judge score}"
case "$TESTSET" in
  wgo) ROOT="$W/data/wgo"; CLUSTER=episode ;;
  fineart100) ROOT="$W/data/fineart100"; CLUSTER=task ;;
  *) echo "TESTSET must be wgo or fineart100"; exit 2 ;;
esac
case "$MODE" in
  task) TASK_MODE=given ;;
  notask) TASK_MODE=none ;;
  *) echo "MODE must be task or notask"; exit 2 ;;
esac
JUDGE_REPO=Qwen/Qwen3-32B-AWQ
JUDGE_DIR="$W/models/$(basename "$JUDGE_REPO")"
PY="$W/.venv/bin/python"
OUT="$W/runs/egolabel-eval/$TESTSET/$MODE/$NAME"
mkdir -p "$OUT"
cd "$W/repo"
log() { echo "EVAL|$(date '+%F %T')|$TESTSET/$MODE/$NAME|$*" | tee -a "$OUT/run.log"; }
STARTED=0   # 1 while a server started by this script runs; a server given through LABEL_URL is never stopped here
trap '[ "$STARTED" = 1 ] && bash benchmark/vm/serve.sh stop >/dev/null' EXIT   # also when a step fails
[ -f "$ROOT/segments.jsonl" ] || { log "missing $ROOT/segments.jsonl"; exit 1; }

if [[ " $STAGES " == *" label "* ]]; then
  log "label start (task_mode=$TASK_MODE)"
  URL="${LABEL_URL:-}"
  if [ -z "$URL" ]; then
    STARTED=1
    REVISION="${REVISION:-}" bash benchmark/vm/serve.sh "$LABELER" 8000 vl
    URL=http://127.0.0.1:8000/v1
  fi
  "$PY" -m benchmark.label --root "$ROOT" --out "$OUT/preds.jsonl" --base-url "$URL" --model "$LABELER" \
    --task-mode "$TASK_MODE" --frames "${FRAMES:-5}" --workers "${WORKERS:-8}" --limit "${LIMIT:-0}" 2>&1 | tee -a "$OUT/run.log"
  if [ "$STARTED" = 1 ]; then bash benchmark/vm/serve.sh stop; STARTED=0; fi
  log "label done"
fi

if [[ " $STAGES " == *" judge "* ]]; then
  [ -f "$JUDGE_DIR/.done" ] || { log "judge weights missing in $JUDGE_DIR"; exit 1; }
  log "judge start"
  STARTED=1
  REVISION= bash benchmark/vm/serve.sh "$JUDGE_DIR" 8001 text "$JUDGE_REPO"
  "$PY" -m benchmark.judge --root "$ROOT" --preds "$OUT/preds.jsonl" --out "$OUT/judged.jsonl" \
    --base-url http://127.0.0.1:8001/v1 --model "$JUDGE_REPO" --cache "$W/runs/judge_cache.jsonl" 2>&1 | tee -a "$OUT/run.log"
  bash benchmark/vm/serve.sh stop; STARTED=0
  log "judge done"
fi

if [[ " $STAGES " == *" score "* ]]; then
  "$PY" -m benchmark.score --root "$ROOT" --judged "$OUT/judged.jsonl" --preds "$OUT/preds.jsonl" \
    --cluster "$CLUSTER" --out "$OUT/score.json" | tee -a "$OUT/run.log"
  log "ok"
fi
