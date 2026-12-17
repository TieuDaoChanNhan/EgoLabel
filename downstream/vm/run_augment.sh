#!/usr/bin/env bash
# Augment run: every demonstration appears twice, once with the dataset's instruction and once with our label.
# Builds the dataset, checks it, trains 30k steps (same settings as the other runs), then runs both tests.
#   D=$HOME/downstream bash downstream/vm/run_augment.sh <run_name> [SYNC=0 for a machine without bucket access]
# Needs $D/data/libero and $D/data/ours (the original and Relabel copies, libero_goal_no_noops/1.0.0) and the
# labels in $D/data/labels/labels_grpo_ds_step240.jsonl. Stops at the first failed check.
set -euo pipefail
D="${D:-$HOME/downstream}"; R="$(cd "$(dirname "$0")/../.." && pwd)"; RUN="${1:-augment-s0}"
PY="$D/.venv/bin/python"; T="$R/downstream/tools/libero_rlds.py"
SRC="$D/data/libero/libero_goal_no_noops/1.0.0"; REL="$D/data/ours/libero_goal_no_noops/1.0.0"
AUG="$D/data/augment/libero_goal_no_noops/1.0.0"; LAB="${LABELS:-$D/data/labels/labels_grpo_ds_step240.jsonl}"
say() { echo "AUG|$(date '+%F %T')|$*"; }

say "check Relabel copy against the original"
"$PY" "$T" check "$SRC" "$REL" "$LAB" || { say "FAILED: Relabel copy check"; exit 1; }
if [ ! -d "$AUG" ]; then say "merge"; "$PY" "$T" merge "$SRC" "$REL" "$AUG" || { say "FAILED: merge"; exit 1; }; fi
N=$(python3 -c "import json,sys; d=json.load(open(sys.argv[1])); print(sum(int(x) for s in d['splits'] for x in s['shardLengths']))" "$AUG/dataset_info.json")
[ "$N" = 856 ] || { say "FAILED: merged dataset lists $N episodes, expected 856"; exit 1; }
say "dataset ok: $N episodes"

say "train $RUN"
D="$D" SYNC="${SYNC:-1}" bash "$R/downstream/vm/train.sh" "$RUN" libero_goal_no_noops "$D/data/augment" || true
grep -aq "Max step .* reached" "$D/runs/$RUN/train.log" || { say "FAILED: training stopped early, see train.log"; exit 1; }
C=$(ls -d "$D/runs/$RUN/outputs/"*"--30000_chkpt")
say "test $C"
bash "$R/downstream/vm/eval_policy.sh" "$RUN" "$C" both
say "done"
