#!/usr/bin/env bash
# One-time setup of a GCP GPU VM (image common-cu129-ubuntu-2204-nvidia-580) for the RoboCerebra policies:
# policy environment, base VLM, RoboCerebra code and test cases, and the scripts. Run on the VM after the repo's
# downstream/ folder was copied to ~/egolabel/downstream.
#   bash ~/egolabel/downstream/rc/gcp_setup.sh > ~/setup.log 2>&1
set -euo pipefail
D=$HOME/downstream; R=$HOME/rc; C=$HOME/egolabel/downstream
mkdir -p "$D" "$R/logs" "$R/gold" "$R/ours"
D=$D bash "$C/vm/setup.sh" env
# The GCP image has no NVIDIA EGL library; MuJoCo needs it to render. Same version as the driver.
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "libnvidia-gl-$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | cut -d. -f1)-server"
HF=$D/.venv/bin/hf; [ -x "$HF" ] || { python3 -m venv "$D/.venv-hf"; "$D/.venv-hf/bin/pip" install -q -U huggingface_hub; HF=$D/.venv-hf/bin/hf; }
"$HF" download Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b config.json config.yaml \
  "checkpoints/step-020792-epoch-01-loss=0.5268.pt" --revision 5cfd2cc6da00c06e0be7abf35d43ec792d8e9498 \
  --local-dir "$D/models/prism-qwen25-0_5b" > /dev/null
echo "GCP|base VLM ok"
[ -d "$R/RoboCerebra/.git" ] || git clone -q --depth 1 https://github.com/buaa-colalab/RoboCerebra.git "$R/RoboCerebra"
"$HF" download qiukingballball/RoboCerebra --repo-type dataset --include "RoboCerebraBench/*" --local-dir "$R/data" > /dev/null
echo "GCP|test cases ok"
L=$R/RoboCerebra/LIBERO/libero/libero; mkdir -p "$R/libero_cfg"
printf 'assets: %s/assets\nbddl_files: %s/bddl_files\nbenchmark_root: %s\ndatasets: %s/../datasets\ninit_states: %s/init_files\n' $L $L $L $L $L > "$R/libero_cfg/config.yaml"
cp "$C/rc/eval_vla.py" "$C/rc/eval_after.sh" "$R/"
mkdir -p "$D/repo/downstream" && cp -r "$C/vm" "$D/repo/downstream/"
echo "GCP|setup done"
