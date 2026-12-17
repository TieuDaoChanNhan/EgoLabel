#!/usr/bin/env bash
# Extract the 5 frames of every needed segment of one source, deleting videos as it goes, and
# upload the frames. Training rows are limited to order < ORDER_MAX (default 40000, the whole pool).
# The split files themselves are not changed; finalize_splits.sh drops segments without frames.
# Usage: bash distill/vm/jobs/frames.sh hdepic|robointer|galaxea
source "$(dirname "$0")/common.sh"
SRC=$1
ORDER_MAX=${ORDER_MAX:-40000}   # extract frames for the whole pool now, so a later extension needs no re-download
cd "$REPO"
sync_down data/splits
SPL=$W/data/splits
FR=$W/data/frames
# With NUM_SHARDS > 1 (HD-EPIC), shard SHARD writes its own manifest frames_hdepic_s<SHARD>.jsonl.
SHARD=${SHARD:-0}; NUM_SHARDS=${NUM_SHARDS:-1}
MAN=$W/data/manifests/frames_$SRC.jsonl
[ "$NUM_SHARDS" -gt 1 ] && MAN=$W/data/manifests/frames_${SRC}_s$SHARD.jsonl
mkdir -p "$FR" "$(dirname $MAN)"
SYNC_PID=
if [ "$SYNC" != none ]; then
    $PY distill/vm/sync.py up "$FR" --watch 600 >$W/logs/frames_sync_$SRC.log 2>&1 &
    SYNC_PID=$!
fi

case $SRC in
hdepic)
    [ -d $W/hd-epic-downloader ] || git clone -q https://github.com/hd-epic/hd-epic-downloader $W/hd-epic-downloader
    git -C $W/hd-epic-downloader checkout -q $HDEPIC_DL_COMMIT
    $PY distill/data/stream_hdepic_frames.py --downloader-repo $W/hd-epic-downloader \
        --splits $SPL/train.jsonl $SPL/val_hdepic.jsonl $SPL/test_hdepic.jsonl --train-order-max $ORDER_MAX \
        --video-dir $W/hdepic_tmp --frames-root $FR --manifest $MAN \
        --downloads ${DOWNLOADS:-8} --shard $SHARD --num-shards $NUM_SHARDS \
        --done-manifests $(ls $W/data/manifests/frames_hdepic*.jsonl 2>/dev/null | grep -v "^$MAN$")
    ;;
robointer)
    # Episodes needed by the training prefix and val, then the per-chunk video download, which keeps
    # only the primary-camera mp4 of those episodes and deletes each tar.
    $PY - "$SPL" "$ORDER_MAX" <<'PYEOF'
import json, sys
from pathlib import Path
spl, order_max = Path(sys.argv[1]), int(sys.argv[2])
rows = [json.loads(l) for l in (spl / "train.jsonl").read_text().splitlines() if l.strip()]
rows = [r for r in rows if r["source"] == "robointer" and int(r["order"]) < order_max]
rows += [json.loads(l) for l in (spl / "val_robointer.jsonl").read_text().splitlines() if l.strip()]
seen, out = set(), []
for r in rows:
    k = (r["src"]["chunk"], r["src"]["episode_index"])
    if k not in seen:
        seen.add(k); out.append({"chunk": k[0], "episode_index": k[1]})
(spl / "robointer_needed_prefix.jsonl").write_text("".join(json.dumps(x) + "\n" for x in out))
print(f"FRAMES|robointer episodes needed: {len(out)}")
PYEOF
    $PY distill/data/download_robointer.py videos --repo-id $ROBOINTER --revision $ROBOINTER_REV \
        --episodes-file $SPL/robointer_needed_prefix.jsonl --output $W/robointer --progress $W/robointer/progress_videos.json
    $PY - "$SPL" "$ORDER_MAX" <<'PYEOF'
import json, sys
from pathlib import Path
spl, order_max = Path(sys.argv[1]), int(sys.argv[2])
rows = [json.loads(l) for l in (spl / "train.jsonl").read_text().splitlines() if l.strip()]
rows = [r for r in rows if r["source"] == "robointer" and int(r["order"]) < order_max]
(spl / "train_robointer_prefix.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
(spl / "val_robointer_copy.jsonl").write_text((spl / "val_robointer.jsonl").read_text())
PYEOF
    $PY distill/data/extract_frames.py --splits $SPL/train_robointer_prefix.jsonl $SPL/val_robointer_copy.jsonl \
        --hdepic-raw-dir /nonexistent --robointer-primary-dir $W/robointer/videos_primary \
        --frames-root $FR --manifest $MAN --workers ${WORKERS:-8}
    ;;
galaxea)
    $PY distill/data/galaxea_frames.py --splits $SPL/train.jsonl $SPL/val_galaxea.jsonl --train-order-max $ORDER_MAX \
        --repo $GALAXEA --revision $GALAXEA_REV --work $W/galaxea --frames-root $FR --manifest $MAN
    ;;
*) echo "unknown source $SRC"; exit 1 ;;
esac

[ -n "$SYNC_PID" ] && kill $SYNC_PID 2>/dev/null || true
sync_up "$FR"
sync_up "$(dirname $MAN)"
$PY - "$MAN" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
ok = sum(r["ok"] for r in rows)
print(f"FRAMES|{sys.argv[1]}: {ok}/{len(rows)} segments ok")
PYEOF
echo "FRAMES|$SRC done"
