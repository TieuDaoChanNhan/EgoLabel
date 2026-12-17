#!/usr/bin/env bash
# Step 2: Flora with its native input on all 743 WGO gold segments.
#   bash gpu_2_flora.sh full           # full precision, NVIDIA's loader (>= 75 GB GPU; downloads 109 GB)
# 4-bit, pipeline checks only; not comparable with the full-precision references, not reported:
#   bash gpu_2_flora.sh convert        # 109 GB streamed through /dev/shm -> ~17 GB NF4
#   bash gpu_2_flora.sh 4bit           # run on the NF4 copy (24 GB GPU)
# SMOKE=1 = 2 episodes. Resumable by episode. OFFLOAD_EMBED=1 (4bit) keeps the embeddings on the CPU.
# Detach long runs:  setsid nohup bash gpu_2_flora.sh full > $LOGS/gpu_2.log 2>&1 &
set -uo pipefail
source "$(dirname "$(readlink -f "$0")")/common.sh"
STEP=${1:-full}; SMOKE=${SMOKE:-0}; OFFLOAD_EMBED=${OFFLOAD_EMBED:-0}

if [ ! -f "$FLORA_HF/config.json" ]; then  # Flora's code and configs, no weights
  "$PY" -c "import sys; from huggingface_hub import snapshot_download as s; \
s('nvidia/Flora-Captioner', revision=sys.argv[1], local_dir=sys.argv[2], ignore_patterns=['*.safetensors'])" \
    "$FLORA_REV" "$FLORA_HF" > /dev/null || { echo "FLORA|code download failed"; exit 1; }
fi

case "$STEP" in
  convert)
    echo "CONVERT|disk free $(df -h "$EXT" | awk 'NR==2{print $4}'), /dev/shm free $(df -h /dev/shm | awk 'NR==2{print $4}')"
    exec "$PY" "$OUT_DIR/flora_to_nf4.py" --out "$FLORA_4BIT" ;;
  full)
    need_gpu 75 || exit 1
    export FLORA_MODEL_CACHE=$FLORA_FULL
    NAME=flora_native_full; MODE=(--mode full) ;;
  4bit)
    [ -f "$FLORA_4BIT/config.json" ] || { echo "FLORA|no NF4 weights; run: bash gpu_2_flora.sh convert"; exit 1; }
    need_gpu 22 || exit 1
    NAME=flora_native_4bit; MODE=(--mode 4bit --weights "$FLORA_4BIT") ;;
  *) echo "usage: bash gpu_2_flora.sh full|convert|4bit"; exit 2 ;;
esac

OUT=$RUNS/$NAME/preds.jsonl; EXTRA=()
[ "$SMOKE" = 1 ] && { OUT=$RUNS/smoke/$NAME/preds.jsonl; EXTRA+=(--episodes 2); }
[ "$OFFLOAD_EMBED" = 1 ] && EXTRA+=(--offload-embed)
cd "$OUT_DIR" && "$PY" flora_native.py --root "$WGO" --out "$OUT" --flora-dir "$FLORA_HF" "${MODE[@]}" "${EXTRA[@]}" \
  2>&1 | grep -v -E 'processor_kwargs|use_fast|cap_pixels_per_frame'
"$PY" - "$OUT" <<'PYEOF'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1])]
print(f"FLORA|{len(rows)} segments, {sum(r['failed'] for r in rows)} empty; examples:")
for r in rows[:5]:
    print("  ", r["segment_id"], "|", r["label"])
PYEOF
echo "FLORA|done $(date +%T). Next: bash gpu_3_judge.sh"
