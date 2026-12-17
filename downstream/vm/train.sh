#!/usr/bin/env bash
# Train VLA-Adapter Pro on one LIBERO dataset with the 32 GB GPU configuration of the VLA-Adapter README
# (batch 8 x gradient accumulation 2, LoRA rank 64, learning rate 2e-4). Only the number of steps differs:
# the README runs up to 200k steps and evaluates saved checkpoints; we fix STEPS in advance.
#   D=$HOME/downstream bash downstream/vm/train.sh <run_name> <dataset_name> [<data_root>]
# Checkpoints (`--<step>_chkpt`, about 3.3 GB each) go to the bucket under downstream/runs/<run_name>/ and
# are deleted from the disk once uploaded; the last one stays for the evaluation. The run stops before
# starting if the disk has less than FREE_GB (default 8) free. Log: $D/runs/<run_name>/train.log.
# NPROC GPUs (default 1), BATCH per GPU (default 8), ACCUM (default 2): the batch of one step is NPROC x BATCH x ACCUM,
# 16 by default; two GPUs with BATCH=8 ACCUM=1 keep it at 16.
# SYNC=0: no bucket upload; every checkpoint stays on the disk (for a machine without bucket access).
set -euo pipefail
D="${D:-$HOME/downstream}"; VLA="$D/LIBERO-Para/eval_scripts/vla-adapter"
RUN="$1"; DATA="$2"; ROOT="${3:-$D/data/libero}"
STEPS="${STEPS:-30000}"; SAVE="${SAVE:-5000}"
OUT="$D/runs/$RUN"; mkdir -p "$OUT/outputs"
[ ! -e "$OUT/train.done" ] || { echo "TRAIN|$RUN already finished"; exit 1; }
FREE=$(df -BG --output=avail "$D" | tail -1 | tr -dc 0-9)
[ "$FREE" -ge "${FREE_GB:-8}" ] || { echo "TRAIN|only ${FREE} GB free, need ${FREE_GB:-8}"; exit 1; }

# The training code loads the base VLM from this fixed folder.
P="$VLA/pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b"
for f in config.json config.yaml checkpoints; do [ -e "$P/$f" ] || ln -s "$D/models/prism-qwen25-0_5b/$f" "$P/$f"; done
export WANDB_MODE=offline TOKENIZERS_PARALLELISM=false
ulimit -n 1048576 2>/dev/null || ulimit -n "$(ulimit -Hn)"   # as high as this machine allows
if [ "${SYNC:-1}" = 1 ]; then
  [ -x "$D/.venv-hf/bin/python" ] && "$D/.venv-hf/bin/python" -c "import boto3" 2>/dev/null || "$D/.venv-hf/bin/pip" install -q boto3
  "$D/.venv-hf/bin/python" "$(dirname "$0")/ckpt_sync.py" "$OUT/outputs" "$RUN" --until-file "$OUT/train.done" \
    > "$OUT/sync.log" 2>&1 &
fi

cd "$VLA"
"$D/.venv/bin/torchrun" --standalone --nnodes 1 --nproc-per-node "${NPROC:-1}" vla-scripts/finetune.py \
  --vlm_path "$P" --config_file_path pretrained_models/configs --data_root_dir "$ROOT" \
  --dataset_name "$DATA" --run_root_dir "$OUT/outputs" \
  --use_film False --num_images_in_input 2 --use_proprio True --use_lora True --use_fz False --use_minivlm True \
  --image_aug True --num_steps_before_decay 200000 --max_steps "$((STEPS + 5))" --save_freq "$SAVE" \
  --save_latest_checkpoint_only False --merge_lora_during_training True \
  --batch_size "${BATCH:-8}" --grad_accumulation_steps "${ACCUM:-2}" --learning_rate 2e-4 --lora_rank 64 \
  --use_pro_version True --run_id_note "$RUN" > "$OUT/train.log" 2>&1 &
PID=$!

# finetune.py does not end its process group after the last step and can hang; stop it once it is done.
while kill -0 "$PID" 2>/dev/null; do
  if grep -aq "Max step .* reached" "$OUT/train.log"; then sleep 120; pkill -P "$PID" || true; kill "$PID" 2>/dev/null || true; break; fi
  sleep 30
done
wait "$PID" 2>/dev/null || true
grep -aq "Max step .* reached" "$OUT/train.log" && echo "TRAIN|$RUN finished" || echo "TRAIN|$RUN stopped early, see train.log"
touch "$OUT/train.done"
wait
