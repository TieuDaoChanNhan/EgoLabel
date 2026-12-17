#!/usr/bin/env bash
# Train one policy for 90k steps from scratch and evaluate its last checkpoint.
#   nohup bash train_90k.sh <run_name> <rlds_root> <train.sh> [<run to wait for>] > ~/rc/logs/<run_name>.log 2>&1 &
set -uo pipefail
D=$HOME/downstream; R=$HOME/rc; RUN=$1; ROOT=$2; TRAIN=$3; AFTER=${4:-}
say() { echo "L90|$RUN|$(date -u '+%H:%M:%S')|$*"; }
if [ -n "$AFTER" ]; then
  say "waiting for the evaluation of $AFTER"
  until grep -q "|DONE" "$R/logs/eval_$AFTER.log"; do sleep 60; done
fi
say "train"
STEPS=90000 SAVE=45000 SYNC=0 D=$D bash "$TRAIN" "$RUN" libero_10_no_noops "$ROOT"
say "evaluate"
STEPS=90000 bash "$R/eval_after.sh" "$RUN"
say "DONE"
