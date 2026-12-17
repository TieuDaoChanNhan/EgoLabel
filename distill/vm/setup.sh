#!/usr/bin/env bash
# Prepare a fresh VM for the distill pipeline. Run from a machine with the GitHub key in ssh-agent:
#   ssh -A -p <port> -i <key> <user>@<IP> 'bash -s' < distill/vm/setup.sh
# Installs tmux, clones or updates the `distill-v2` branch in /data/egolabel/repo, creates two virtual
# environments (vLLM for serving, transformers+peft for training) and checks the environment.
# Safe to run again. Nothing secret is printed.
set -e
BRANCH=${BRANCH:-distill-v2}
REPO=/data/egolabel/repo
VLLM_VERSION=${VLLM_VERSION:-0.34.0}

# Keep the VM: the idle watchdog must not delete it between jobs (it is deleted by hand).
sudo mkdir -p /etc/egolabel && sudo touch /etc/egolabel/keep-alive

if ! command -v tmux >/dev/null; then
    sudo apt-get update -q >/tmp/apt-update.log
    sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -q tmux ffmpeg >/tmp/apt-tmux.log
fi
mkdir -p /data/egolabel /data/hf /data/work
export GIT_SSH_COMMAND="ssh -o StrictHostKeyChecking=accept-new"
if [ -d $REPO/.git ]; then
    git -C $REPO fetch -q && git -C $REPO checkout -q $BRANCH && git -C $REPO pull -q
else
    git clone -q -b $BRANCH git@github.com:HashBrake/egolabel.git $REPO
fi

# Serving: vLLM in its own environment.
if [ ! -x /data/venv-vllm/bin/vllm ]; then
    python3 -m venv /data/venv-vllm
    /data/venv-vllm/bin/pip install -q --upgrade pip
    /data/venv-vllm/bin/pip install -q "vllm==$VLLM_VERSION"
fi
# Training and CPU tools: reuse the image's torch, pin the libraries the runs used.
if [ ! -x /data/venv-train/bin/python ]; then
    python3 -m venv --system-site-packages /data/venv-train
    /data/venv-train/bin/pip install -q --upgrade pip
fi
/data/venv-train/bin/pip install -q "transformers==5.22.2" "peft==0.22.0" "accelerate==1.16.0" \
    requests numpy opencv-python-headless pyarrow pandas "huggingface_hub[cli]" boto3 matplotlib pytest
if ! /data/venv-train/bin/python -c "import torch" 2>/dev/null; then
    ln -sf /opt/egolabel/.venv/lib/python3*/site-packages/torch* /data/venv-train/lib/python3*/site-packages/ 2>/dev/null || true
fi

cat > /data/env.sh <<'ENV'
export HF_HOME=/data/hf
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/data/egolabel/repo
cd /data/egolabel/repo
ENV

echo "commit   $(git -C $REPO rev-parse --short HEAD) ($(git -C $REPO branch --show-current))"
echo "gpu      $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader)"
echo "disk     $(df -h /data | awk 'NR == 2 {print $4 " free"}')"
echo "tmux     $(tmux -V)"
echo "vllm     $(/data/venv-vllm/bin/python -c 'import vllm; print(vllm.__version__)' 2>&1 | tail -1)"
/data/venv-train/bin/python -c "import torch, transformers, peft; print('train   ', torch.__version__, 'cuda', torch.cuda.is_available(), 'transformers', transformers.__version__, 'peft', peft.__version__)"
curl -s -o /dev/null -w "hf       HTTP %{http_code} from huggingface.co\n" https://huggingface.co/api/models/Qwen/Qwen3-VL-4B-Instruct
HF_HOME=/data/hf /data/venv-train/bin/hf auth whoami >/dev/null 2>&1 && echo "hf auth  logged in" || echo "hf auth  NOT logged in (run: hf auth login)"
test -f /etc/egolabel/keep-alive && echo "keep     keep-alive on (VM is not auto-deleted; delete it by hand)"
test -s ~/.egolabel-runs.env && echo "bucket   credentials file present" || echo "bucket   MISSING ~/.egolabel-runs.env"
