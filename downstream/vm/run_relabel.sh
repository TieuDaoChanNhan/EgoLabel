#!/usr/bin/env bash
# One Relabel run: write the dataset copy with the given labels, check it, train 30k steps (same settings as
# the other runs), then run both tests.
#   D=$HOME/downstream LABELS=<labels.jsonl> bash downstream/vm/run_relabel.sh <run_name> [SYNC=0 for a machine without bucket access]
# The copy goes to $D/data/<run_name>/libero_goal_no_noops/1.0.0. Stops at the first failed check.
set -euo pipefail
D="${D:-$HOME/downstream}"; R="$(cd "$(dirname "$0")/../.." && pwd)"; RUN="${1:?run name}"
PY="$D/.venv/bin/python"; T="$R/downstream/tools/libero_rlds.py"; LAB="${LABELS:?labels.jsonl}"
SRC="$D/data/libero/libero_goal_no_noops/1.0.0"; DST="$D/data/$RUN/libero_goal_no_noops/1.0.0"
say() { echo "REL|$(date '+%F %T')|$*"; }

[ -d "$DST" ] || { say "write copy"; "$PY" "$T" write "$SRC" "$LAB" "$DST" || { say "FAILED: write"; exit 1; }; }
"$PY" "$T" check "$SRC" "$DST" "$LAB" || { say "FAILED: copy check"; exit 1; }
say "dataset ok"

say "train $RUN"
D="$D" SYNC="${SYNC:-1}" bash "$R/downstream/vm/train.sh" "$RUN" libero_goal_no_noops "$D/data/$RUN" || true
grep -aq "Max step .* reached" "$D/runs/$RUN/train.log" || { say "FAILED: training stopped early, see train.log"; exit 1; }
C=$(ls -d "$D/runs/$RUN/outputs/"*"--30000_chkpt")
say "test $C"
bash "$R/downstream/vm/eval_policy.sh" "$RUN" "$C" both
say "done"
