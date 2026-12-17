#!/usr/bin/env bash
# Build the candidate segments of one source from its annotations (no video), then upload them.
# Usage: bash distill/vm/jobs/prep_sources.sh hdepic|robointer|galaxea
# Output: $W/data/sources/<source>/...  (mirrored to the bucket)
source "$(dirname "$0")/common.sh"
SRC=$1
OUT=$W/data/sources/$SRC
mkdir -p "$OUT"
cd "$REPO"

case $SRC in
hdepic)
    # Annotations and the official downloader, at the pinned commits.
    [ -d $W/hd-epic-annotations ] || git clone -q https://github.com/hd-epic/hd-epic-annotations $W/hd-epic-annotations
    git -C $W/hd-epic-annotations checkout -q $HDEPIC_ANN_COMMIT
    [ -d $W/hd-epic-downloader ] || git clone -q https://github.com/hd-epic/hd-epic-downloader $W/hd-epic-downloader
    git -C $W/hd-epic-downloader checkout -q $HDEPIC_DL_COMMIT
    # 13,334 training segments so the pool can grow to 40k (3 x 13,333); val P09, test P03.
    $PY distill/data/hdepic_segments.py --annotations-dir $W/hd-epic-annotations \
        --video-durations distill/results/data/hd_epic_video_durations.tsv --seed 0 \
        --n-train 13334 --n-val 1000 --n-test 1500 \
        --out-train $OUT/train_hdepic.jsonl --out-val $OUT/val_hdepic.jsonl --out-test $OUT/test_hdepic.jsonl \
        --filter-report $OUT/filter_report.json
    ;;
robointer)
    # Same 20 parquet chunks as the original build (0, 8, ..., 152).
    chunks=$(seq -s, 0 8 152)
    $PY distill/data/download_robointer.py data --repo-id $ROBOINTER --revision $ROBOINTER_REV \
        --chunks "$chunks" --output $W/robointer --progress $W/robointer/progress_data.json
    $HF download $ROBOINTER range_nop_droid_all.json --repo-type dataset \
        --revision $ROBOINTER_REV --local-dir $W/robointer >/dev/null
    $PY distill/data/robointer_segments.py --parquet-root $W/robointer/parquet \
        --range-nop $W/robointer/range_nop_droid_all.json \
        --exclude-json benchmark/results/wgo_robointer_episodes.json \
        --fps 10.0 --seed 0 --out $OUT/candidates.jsonl --filter-report $OUT/filter_report.json
    ;;
galaxea)
    $PY distill/analysis/galaxea_survey.py --repo $GALAXEA --revision $GALAXEA_REV --out $OUT/survey.json
    $PY -m benchmark.wgo_source_episodes --out $OUT/wgo_source_episodes.json
    if [ -f distill/data/galaxea_segments.py ]; then
        $PY distill/data/galaxea_segments.py --repo $GALAXEA --revision $GALAXEA_REV --work $W/galaxea --seed 0 \
            --out $OUT/candidates.jsonl --filter-report $OUT/filter_report.json
    else
        echo "PREP|galaxea_segments.py not written yet: survey only"
    fi
    ;;
*) echo "unknown source $SRC"; exit 1 ;;
esac
sync_up "$OUT"
echo "PREP|$SRC done"
