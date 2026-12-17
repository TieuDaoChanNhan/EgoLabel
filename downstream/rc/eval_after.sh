#!/usr/bin/env bash
# Wait for a training run to finish, then evaluate its last checkpoint with RoboCerebra's evaluation: the Ideal cases
# first, then the other five types. 5 trials per case. Logs and result files go to ~/rc/eval/<run>/.
#   nohup bash eval_after.sh <run_name> > ~/rc/logs/eval_<run_name>.log 2>&1 &
set -uo pipefail
D=$HOME/downstream; R=$HOME/rc; RUN=$1; OUT=$R/eval/$RUN; mkdir -p "$OUT"
say() { echo "EV|$RUN|$(date -u '+%H:%M:%S')|$*"; }
say "waiting for training"
while [ ! -e "$D/runs/$RUN/train.done" ]; do sleep 60; done
grep -aq "Max step .* reached" "$D/runs/$RUN/train.log" || { say "STOP: training did not finish"; exit 1; }
C=$(ls -d "$D/runs/$RUN"/outputs/*"${STEPS:-30000}"_chkpt | tail -1)
say "checkpoint $C"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export LIBERO_CONFIG_PATH=$R/libero_cfg PYTHONPATH=$R/RoboCerebra/LIBERO
ulimit -Sn "$(ulimit -Hn)"
cd "$D/LIBERO-Para/eval_scripts/vla-adapter"
run() { # name, task types
  "$D/.venv/bin/python" "$R/eval_vla.py" --pretrained_checkpoint "$C" --robocerebra_root "$R/data/RoboCerebraBench" \
    --init_files_root "$R/data/RoboCerebraBench/init_files" --task_types "$2" --num_trials_per_task 5 \
    --local_log_dir "$OUT/$1" > "$OUT/$1.log" 2>&1
  say "$1 finished rc=$?"; grep -a -A2 "OVERALL" "$OUT/$1.log" | tail -3
}
run ideal '["Ideal"]'
run others '["Mix","Random_Disturbance","Observation_Mismatching","Memory_Execution","Memory_Exploration"]'
say "DONE"
