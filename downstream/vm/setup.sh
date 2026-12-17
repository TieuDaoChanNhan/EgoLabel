#!/usr/bin/env bash
# One-time setup of a GPU VM (Ubuntu 22.04, NVIDIA driver 570 or newer) for the LIBERO test.
# Builds the policy environment in $D/.venv (VLA-Adapter + LIBERO-Para), separate from benchmark/.
#   D=$HOME/downstream bash downstream/vm/setup.sh env     # environment
#   D=$HOME/downstream bash downstream/vm/setup.sh fetch   # checkpoint, LIBERO-Goal data, base VLM
# Both are idempotent and can run at the same time; downloads resume after an interruption.
set -euo pipefail
D="${D:-$HOME/downstream}"
PARA="$D/LIBERO-Para"                    # LIBERO-Para, with VLA-Adapter inside, as its eval guide expects
VLA="$PARA/eval_scripts/vla-adapter"
PARA_COMMIT=6338dd06aae4468553d736cbbf5354989de08fc4
VLA_COMMIT=23fa0c9c159e2aa04341cdd3e924f44061311060
# VLA-Adapter pins torch 2.2.0, which has no RTX 50-series (sm_120) kernels: use the first CUDA 12.8 release.
TORCH_PINS=$'torch==2.7.1\ntorchvision==0.22.1\ntorchaudio==2.7.1'
CKPT_REPO=VLA-Adapter/LIBERO-Goal-Pro;                         CKPT_REV=2ae84b8275a0c35c1b6751573a71468e1c080825
VLM_REPO=Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b; VLM_REV=5cfd2cc6da00c06e0be7abf35d43ec792d8e9498
DATA_REPO=openvla/modified_libero_rlds;                         DATA_REV=6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551
export PIP_DISABLE_PIP_VERSION_CHECK=1 DEBIAN_FRONTEND=noninteractive UV_HTTP_TIMEOUT=600 HF_HUB_DOWNLOAD_TIMEOUT=60
mkdir -p "$D"/{data,logs}

checkout() {  # checkout <url> <dir> <commit>: shallow fetch of one commit
  [ -d "$2/.git" ] || git init -q "$2"
  git -C "$2" fetch -q --depth 1 "$1" "$3" && git -C "$2" checkout -q "$3"
}

retry() { for i in 1 2 3 4 5; do "$@" && return 0; echo "SETUP|retry $i: $*"; sleep 30; done; return 1; }

env_setup() {
  # EGL libraries for headless MuJoCo rendering.
  sudo -E apt-get update -qq
  sudo -E apt-get install -y -qq git python3-venv python3-dev build-essential ffmpeg libegl1 libgl1 libopengl0 libglib2.0-0
  retry checkout https://github.com/cau-hai-lab/LIBERO-Para.git "$PARA" "$PARA_COMMIT"
  retry checkout https://github.com/OpenHelix-Team/VLA-Adapter.git "$VLA" "$VLA_COMMIT"

  [ -x "$D/.venv/bin/python" ] || python3 -m venv "$D/.venv"
  "$D/.venv/bin/pip" install -q -U pip uv
  UV=("$D/.venv/bin/uv" pip install -q --python "$D/.venv/bin/python" --torch-backend cu128)
  printf '%s\n' "$TORCH_PINS" > "$D/torch-pins.txt"
  retry "${UV[@]}" -r "$D/torch-pins.txt"
  retry "${UV[@]}" --override "$D/torch-pins.txt" -e "$VLA"
  # Eval dependencies, as in LIBERO-Para's VLA-Adapter guide.
  # imageio[ffmpeg] (from VLA-Adapter's libero_requirements.txt) writes the rollout videos.
  retry "${UV[@]}" --override "$D/torch-pins.txt" "numpy<2" robosuite==1.4.0 bddl==1.0.1 future easydict matplotlib \
    gym==0.25.2 msgpack msgpack-numpy "imageio[ffmpeg]"
  retry "${UV[@]}" --override "$D/torch-pins.txt" --config-settings editable_mode=compat -e "$PARA"
  # tensorflow-metadata >= 1.17 needs protobuf 5 at runtime although it accepts 4.25; on Python 3.10
  # 1.16.1 needs protobuf < 4.21, and wandb 0.16 is the last release that accepts that protobuf.
  # robosuite 1.4.0 fails on recent MuJoCo (joint-type assertion with 3.17); 3.1.6 works.
  retry "${UV[@]}" --override "$D/torch-pins.txt" tensorflow-metadata==1.16.1 protobuf==3.20.3 wandb==0.16.6 mujoco==3.1.6
  # VLA-Adapter trains with FlashAttention 2. The official prebuilt wheel for torch 2.7 / Python 3.10 runs on
  # sm_120 (checked against PyTorch SDPA); building it from source would take hours.
  FA=flash_attn-2.8.3.post2+cu12torch2.7cxx11abiTRUE-cp310-cp310-linux_x86_64.whl
  [ -f "$D/wheels/$FA" ] || { mkdir -p "$D/wheels"; retry curl -sSfL -o "$D/wheels/$FA" \
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/${FA//+/%2B}"; }
  retry "${UV[@]}" --no-deps "$D/wheels/$FA"
  # On first import LIBERO asks for a dataset path on stdin; "N" keeps its default paths.
  (cd "$PARA" && printf 'N\n' | "$D/.venv/bin/python" -c "from libero.libero import set_libero_default_path; set_libero_default_path()")
  "$D/.venv/bin/python" - <<'EOF'
import torch, transformers, robosuite
print("SETUP|torch", torch.__version__, "cuda", torch.version.cuda, "gpu", torch.cuda.get_device_name(0),
      "capability", torch.cuda.get_device_capability(0))
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16); print("SETUP|matmul ok", float((x @ x).float().abs().mean()) > 0)
print("SETUP|transformers", transformers.__version__, "robosuite", robosuite.__version__)
EOF
  "$D/.venv/bin/pip" freeze > "$D/logs/freeze.txt"
  echo "SETUP|env ok"
}

fetch() {
  [ -x "$D/.venv/bin/hf" ] || { python3 -m venv "$D/.venv-hf"; "$D/.venv-hf/bin/pip" install -q -U huggingface_hub; }
  HF="$D/.venv/bin/hf"; [ -x "$HF" ] || HF="$D/.venv-hf/bin/hf"
  retry "$HF" download "$CKPT_REPO" --revision "$CKPT_REV" --local-dir "$D/models/LIBERO-Goal-Pro" >/dev/null
  echo "SETUP|checkpoint ok"
  retry "$HF" download "$DATA_REPO" --repo-type dataset --revision "$DATA_REV" --include "libero_goal_no_noops/*" \
    --local-dir "$D/data/libero" >/dev/null
  echo "SETUP|data ok"
  # Only the files VLA-Adapter loads (config and the final checkpoint), not the earlier checkpoints.
  retry "$HF" download "$VLM_REPO" config.json config.yaml "checkpoints/step-020792-epoch-01-loss=0.5268.pt" \
    --revision "$VLM_REV" --local-dir "$D/models/prism-qwen25-0_5b" >/dev/null
  echo "SETUP|vlm ok"
  du -sh "$D"/models/* "$D"/data/libero
}

case "${1:-}" in
  env) env_setup ;;
  fetch) fetch ;;
  *) echo "usage: setup.sh env|fetch"; exit 2 ;;
esac
