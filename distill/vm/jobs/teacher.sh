#!/usr/bin/env bash
# Teacher rewrite of the training labels (the `cleaned` arm). Usage:
#   bash distill/vm/jobs/teacher.sh label qwen36 [START END]   # cleaned labels for order [START, END) of the pool
# Serves the teacher, then runs distill/teacher/rewrite_labels.py. Outputs under $W/teacher/.
# LIMIT=N labels only N rows per call (smoke test); TAG=x writes to $W/teacher_x/ instead.
# Resumable: earlier output is fetched first and rows already labeled are skipped.
source "$(dirname "$0")/common.sh"
cd "$REPO"
MODE=$1; NAME=$2
[ "$MODE" = label ] || { echo "unknown mode $MODE (only: label)"; exit 1; }
case $NAME in
    qwen36) MODEL=$TEACHER_QWEN36; REV=$TEACHER_QWEN36_REV ;;
    *) echo "unknown teacher $NAME (only: qwen36)"; exit 1 ;;
esac
sync_down data/final
F=$W/data/final
FR=$W/data/frames
[ -d "$FR" ] || sync_down data/frames
TDIR=teacher${TAG:+_$TAG}
OUT=$W/$TDIR/$NAME
sync_down $TDIR/$NAME || true
mkdir -p "$OUT"
UTIL=$(mem_util 31000)

serve_start 8000 $OUT/server.log "$MODEL" --revision "$REV" --served-model-name teacher \
    --gpu-memory-utilization "$UTIL" --max-model-len 8192 --limit-mm-per-prompt '{"image": 5}'     --max-num-seqs 64   # rewrite_labels sends 16 at a time; 64 also fits the Mamba cache of the hybrid Qwen3.6
trap 'serve_stop 8000; vram_stop; bg_sync_stop' EXIT   # also when a later step fails
vram_start $OUT/vram_$MODE.txt
bg_sync_start "$OUT" 900
rewrite() {  # rows out [extra args]
    local rows=$1 out=$2; shift 2
    local t0=$(date +%s)
    $PY distill/teacher/rewrite_labels.py --rows $rows --frames-root "$FR" --out "$out" \
        --model teacher --teacher "$NAME" ${LIMIT:+--limit $LIMIT} "$@"
    local n=$(wc -l <"$out")
    echo "TIMING|$NAME arm=cleaned wall_s=$(( $(date +%s) - t0 )) segments=$n" | tee -a $OUT/timing.txt
}
case $MODE in
    label)  ARM=cleaned; START=${3:-0}; END=${4:-12000}
            # The pool (ordered beyond 12k) holds every training segment; train.jsonl is its first 12k.
            ROWS=$F/train_pool.jsonl; [ -s $ROWS ] || ROWS=$F/train.jsonl
            rewrite "$ROWS" $OUT/train_labels_${ARM}_${START}_${END}.jsonl --order-start $START --order-end $END
            if [ -z "${TAG:-}" ]; then   # a tagged (smoke) run never touches the study's labels
                mkdir -p $W/labels
                sync_down labels || true
                cp $OUT/train_labels_${ARM}_${START}_${END}.jsonl $W/labels/labels_${ARM}_${START}_${END}.jsonl
                # labels_<arm>.jsonl = every labeled range, one row per segment, in order.
                $PY - "$W/labels" "$ARM" <<'PYEOF'
import json, sys
from pathlib import Path
d, arm = Path(sys.argv[1]), sys.argv[2]
rows = {}
for f in sorted(d.glob(f"labels_{arm}_*_*.jsonl")):
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[r["segment_id"]] = r
out = sorted(rows.values(), key=lambda r: r.get("order", 0))
(d / f"labels_{arm}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + chr(10) for r in out), encoding="utf-8")
print(f"TEACHER|labels_{arm}.jsonl rows={len(out)}")
PYEOF
                sync_up $W/labels
            fi ;;
    *) echo "unknown mode $MODE"; exit 1 ;;
esac
bg_sync_stop
vram_stop
serve_stop 8000
echo "RUN|peak_vram_mib=$(sort -n $OUT/vram_$MODE.txt | tail -1)" | tee -a $OUT/timing.txt
sync_up "$OUT"
echo "TEACHER|$MODE $NAME done"
