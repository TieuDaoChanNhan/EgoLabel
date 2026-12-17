#!/usr/bin/env bash
# One policy on a GCP VM with 2 GPUs: train 90k steps (batch 16 = 2 GPUs x 8), save a checkpoint every 10k steps and
# copy each to the bucket, then evaluate the 30k, 60k and 90k checkpoints (RoboCerebra, 5 trials per case) and copy
# the results to the bucket. Needs gcp_setup.sh done and the RLDS data in place.
#   nohup bash gcp_run.sh <run_name> <rlds_root> > ~/rc/logs/<run_name>.log 2>&1 &
# STOP_VM=1 stops the VM at the end (the disk and the bucket copy stay).
set -uo pipefail
D=$HOME/downstream; R=$HOME/rc; RUN=$1; ROOT=$2; T=$HOME/egolabel/downstream/vm/train.sh
B=gs://YOUR_BUCKET/downstream/rc/$RUN
say() { echo "GR|$RUN|$(date -u '+%H:%M:%S')|$*"; }

# Copy each finished checkpoint to the bucket; one that was written more than 3 minutes ago is complete.
upload() {
  while true; do
    for c in "$D/runs/$RUN"/outputs/*_chkpt; do
      [ -d "$c" ] || continue; n=$(basename "$c" | grep -oE '[0-9]+_chkpt'); [ -e "$c/.uploaded" ] && continue
      [ -n "$(find "$c" -mmin -3 -print -quit)" ] && continue
      if gcloud storage cp -r "$c" "$B/$n" > /dev/null 2>> "$R/logs/$RUN.upload.err"; then touch "$c/.uploaded"; say "uploaded $n"; fi
    done
    [ -e "$D/runs/$RUN/train.done" ] && [ -z "$(find "$D/runs/$RUN/outputs" -maxdepth 2 -name '*_chkpt' ! -exec test -e '{}/.uploaded' \; -print -quit)" ] && break
    sleep 120
  done
}

say "train"
upload & UP=$!
STEPS=90000 SAVE=10000 SYNC=0 NPROC=2 BATCH=8 ACCUM=1 D=$D bash "$T" "$RUN" libero_10_no_noops "$ROOT"
grep -aq "Max step .* reached" "$D/runs/$RUN/train.log" || { say "STOP: training did not finish"; exit 1; }
say "training done, waiting for the uploads"; wait "$UP"

export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export LIBERO_CONFIG_PATH=$R/libero_cfg PYTHONPATH=$R/RoboCerebra/LIBERO
ulimit -Sn "$(ulimit -Hn)"
cd "$D/LIBERO-Para/eval_scripts/vla-adapter"
ev() { # step gpu name types
  local C OUT; C=$(ls -d "$D/runs/$RUN"/outputs/*"$1"_chkpt | tail -1); OUT=$R/eval/$RUN-$1; mkdir -p "$OUT"
  CUDA_VISIBLE_DEVICES=$2 "$D/.venv/bin/python" "$R/eval_vla.py" --pretrained_checkpoint "$C" \
    --robocerebra_root "$R/data/RoboCerebraBench" --init_files_root "$R/data/RoboCerebraBench/init_files" \
    --task_types "$4" --num_trials_per_task 5 --local_log_dir "$OUT/$3" > "$OUT/$3.log" 2>&1
  say "eval $1 $3 finished rc=$?"
}
G0='["Ideal","Mix","Random_Disturbance"]'; G1='["Observation_Mismatching","Memory_Execution","Memory_Exploration"]'
# Two evaluations at a time, one per GPU, 30 cases each: 30k, then 60k, then 90k.
for S in 30000 60000 90000; do
  ev $S 0 g0 "$G0" & P0=$!; ev $S 1 g1 "$G1" & P1=$!; wait $P0 $P1
done
gcloud storage cp -r "$R/eval" "$B/eval" > /dev/null 2>&1 && say "results copied to $B/eval"
say "DONE"
[ "${STOP_VM:-0}" = 1 ] && sudo shutdown -h now
