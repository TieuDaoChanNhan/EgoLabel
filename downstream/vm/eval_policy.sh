#!/usr/bin/env bash
# Evaluate one trained policy on the L40: LIBERO-Goal (10 tasks x 50 trials, file-name instructions), then
# LIBERO-Para (all 4,092 bddl files, 1 trial each). Same commands and seed as the step-1 checks.
#   bash downstream/vm/eval_policy.sh <name> <checkpoint_dir> [goal|para|both]   (default goal)
set -uo pipefail
N=$1; C=$2; WHAT=${3:-goal}; D=$HOME/downstream; PY=$D/.venv/bin/python
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
ulimit -n 1048576
G=$D/runs/$N-goal; P=$D/runs/$N-para; mkdir -p $G $P
if [ $WHAT != para ]; then
cd $D/LIBERO-Para/eval_scripts/vla-adapter
$PY $D/repo/downstream/eval/libero_goal.py --pretrained_checkpoint $C --task_suite_name libero_goal --use_proprio True \
  --num_images_in_input 2 --use_film False --use_pro_version True --num_trials_per_task 50 --local_log_dir $G > $G/stdout.log 2>&1
echo "EVALP|$N goal rc=$? success $(grep -ac 'Success: True' $G/stdout.log)/$(grep -acE 'Success: (True|False)' $G/stdout.log)"
fi
if [ $WHAT != goal ]; then
cd $D/LIBERO-Para
$PY eval_scripts/examples/eval_vla_adapter.py --pretrained_checkpoint $C --seed 7 --mode para --output_dir $P/ > $P/stdout.log 2>&1
echo "EVALP|$N para rc=$?"; ls $P | head
fi
echo "EVALP|$N done"
