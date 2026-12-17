#!/usr/bin/env bash
# Sanity and speed test on a GCP VM with 2 GPUs: training speed on 1 GPU and on 2 GPUs (same batch of 16), one
# checkpoint save, and one evaluation case. Needs gcp_setup.sh done and ~/rc/gold/rlds in place. Scores are meaningless.
#   nohup bash ~/egolabel/downstream/rc/gcp_smoke.sh > ~/smoke.log 2>&1 &
set -uo pipefail
D=$HOME/downstream; R=$HOME/rc; T=$HOME/egolabel/downstream/vm/train.sh
say() { echo "SMOKE|$(date -u '+%H:%M:%S')|$*"; }
speed() { # name nproc batch accum steps save
  rm -rf "$D/runs/$1"; local t0=$(date +%s)
  STEPS=$5 SAVE=$6 SYNC=0 NPROC=$2 BATCH=$3 ACCUM=$4 D=$D bash "$T" "$1" libero_10_no_noops "$R/gold/rlds" > "$R/logs/$1.out" 2>&1
  say "$1 nproc=$2 batch=$3 accum=$4 steps=$5: $(( $(date +%s) - t0 )) s in total; last progress: $(tr '\r' '\n' < "$D/runs/$1/train.log" | grep -aoE '[0-9]+/[0-9]+ \[[^]]*\]' | tail -1)"
  grep -aE "Traceback|Error" "$D/runs/$1/train.log" | head -3
}
speed smoke-1gpu 1 8 2 405 100000
speed smoke-2gpu 2 8 1 405 400
C=$(ls -d "$D"/runs/smoke-2gpu/outputs/*400_chkpt 2>/dev/null | tail -1)
say "checkpoint: ${C:-none} $(du -sh "$C" 2>/dev/null | cut -f1)"
[ -n "$C" ] || exit 1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false LIBERO_CONFIG_PATH=$R/libero_cfg PYTHONPATH=$R/RoboCerebra/LIBERO
ulimit -Sn "$(ulimit -Hn)"
S=$R/smoke; rm -rf "$S"; mkdir -p "$S/bench/Ideal"; ln -s "$R/data/RoboCerebraBench/Ideal/case1" "$S/bench/Ideal/case1"
ln -s "$R/data/RoboCerebraBench/init_files" "$S/bench/init_files"
cd "$D/LIBERO-Para/eval_scripts/vla-adapter"; t0=$(date +%s)
timeout 1500 "$D/.venv/bin/python" "$R/eval_vla.py" --pretrained_checkpoint "$C" --robocerebra_root "$S/bench" \
  --init_files_root "$S/bench/init_files" --task_types '["Ideal"]' --num_trials_per_task 1 --local_log_dir "$S/logs" > "$S/out.log" 2>&1
say "eval rc=$? in $(( $(date +%s) - t0 )) s (one case, one trial)"
grep -aE "RCE\||Subtask|OVERALL|Traceback|Error" "$S/out.log" | tail -8
say DONE
