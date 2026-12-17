#!/usr/bin/env bash
# Combine the three sources' candidates into the final splits (once all prep_sources.sh jobs are done).
# Output: $W/data/splits/{train,val_hdepic,val_robointer,val_galaxea,test_hdepic}.jsonl (+ report)
source "$(dirname "$0")/common.sh"
cd "$REPO"
sync_down data/sources
S=$W/data/sources
OUT=$W/data/splits
GAL=()
if [ -s $S/galaxea/candidates.jsonl ]; then
    GAL=(--galaxea-candidates $S/galaxea/candidates.jsonl --n-train-galaxea 13333 --n-val-galaxea 300)
    [ -s $S/galaxea/wgo_exclude.json ] && GAL+=(--exclude-galaxea-json $S/galaxea/wgo_exclude.json)
fi
$PY distill/data/build_splits.py --hdepic-train $S/hdepic/train_hdepic.jsonl \
    --hdepic-val $S/hdepic/val_hdepic.jsonl --hdepic-test $S/hdepic/test_hdepic.jsonl \
    --robointer-candidates $S/robointer/candidates.jsonl \
    --exclude-json benchmark/results/wgo_robointer_episodes.json \
    --seed 0 --n-train-robointer 13333 --n-val-robointer 300 --max-per-label 10 "${GAL[@]}" \
    --out-dir $OUT --report $OUT/report.json
sync_up "$OUT"
echo "SPLITS|done"
