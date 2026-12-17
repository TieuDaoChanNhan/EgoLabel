#!/usr/bin/env bash
# On the second GPU VM, after vm/setup.sh env: rebuild the RoboCerebra training data, check it is the same list of
# episodes as on the labeling VM (index_reference.jsonl), swap in B's labels and train the "Ours" policy.
# Needs in ~/rc: fetch.py, convert.py, libero_rlds.py, train.sh, labels_B.jsonl, index_reference.jsonl, and the
# features.json / dataset_info.json of libero_goal_no_noops under ~/downstream/data/libero.
set -euo pipefail
D=$HOME/downstream; R=$HOME/rc; PY=$D/.venv/bin/python
say() { echo "OURS|$(date -u '+%H:%M:%S')|$*"; }
say "wait for environment setup"
while pgrep -f "[s]etup.sh env" >/dev/null; do sleep 60; done
$PY -c "import torch, flash_attn, robosuite, tensorflow, libero; assert torch.cuda.is_available()"
say "fetch base VLM"
"$D/.venv/bin/hf" download Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b config.json config.yaml \
  "checkpoints/step-020792-epoch-01-loss=0.5268.pt" --revision 5cfd2cc6da00c06e0be7abf35d43ec792d8e9498 \
  --local-dir "$D/models/prism-qwen25-0_5b" >/dev/null
say "fetch demonstrations"
"$PY" "$R/fetch.py"
[ -d "$R/RoboCerebra" ] || git clone -q --depth 1 https://github.com/buaa-colalab/RoboCerebra.git "$R/RoboCerebra"
L=$R/RoboCerebra/LIBERO/libero/libero; mkdir -p "$R/libero_cfg"
printf 'assets: %s/assets\nbddl_files: %s/bddl_files\nbenchmark_root: %s\ndatasets: %s/../datasets\ninit_states: %s/init_files\n' $L $L $L $L $L > "$R/libero_cfg/config.yaml"
say "convert"
rm -rf "$R/gold"; ulimit -Sn 100000   # soft limit only, so train.sh can still raise it
LIBERO_CONFIG_PATH=$R/libero_cfg PYTHONPATH=$R/RoboCerebra/LIBERO "$PY" "$R/convert.py" "$R/gold" > "$R/logs/convert.log" 2>&1 || true
grep -a "RC|done" "$R/logs/convert.log"
cmp <(tr -d '\r' < "$R/gold/index.jsonl") <(tr -d '\r' < "$R/index_reference.jsonl") || { say "STOP: episode list differs from the labeling VM"; exit 1; }
say "same episodes as on the labeling VM"
rm -rf "$R/ours"
"$PY" "$R/libero_rlds.py" write "$R/gold/rlds/libero_10_no_noops/1.0.0" "$R/labels_B.jsonl" "$R/ours/rlds/libero_10_no_noops/1.0.0"
"$PY" "$R/libero_rlds.py" check "$R/gold/rlds/libero_10_no_noops/1.0.0" "$R/ours/rlds/libero_10_no_noops/1.0.0" "$R/labels_B.jsonl" | tail -2
say "train"
SYNC=0 SAVE=10000 D=$D bash "$R/train.sh" rc-ours-s0 libero_10_no_noops "$R/ours/rlds"
say "DONE"
