#!/usr/bin/env bash
# Data-parallel check: the real train_lora.py, 2 steps (32 samples), LoRA dropout off, on 1 GPU and on every
# GPU of the VM. Per-step losses and the adapters after 2 steps must agree up to bf16 rounding.
#   bash distill/v3/smoke/dp_check.sh <model dir> <sft rows> <labels> <frames> <out dir>
set -uo pipefail
M=$1; ROWS=$2; LAB=$3; FR=$4; OUT=$5
W=/opt/v3; PY=$W/.venv/bin/python; NG=$(nvidia-smi -L | wc -l)
mkdir -p $OUT
run() {  # run <name> <launcher...>
    local n=$1; shift
    EGOLABEL_LORA_DROPOUT=0 "$@" distill/sft/train_lora.py --model-dir "$M" --arm cleaned --train $ROWS \
        --labels-cleaned $LAB --order-start 0 --order-end 32 --frames-root $FR --out-dir $OUT/$n \
        --warmup-steps 1 --checkpoint-samples 32 --state-samples 32 --seed 0 --vram-budget-mib 39000 \
        --task-dropout > $OUT/$n.log 2>&1
    echo "DP|$n rc=$?"
}
CUDA_VISIBLE_DEVICES=0 run one $PY
run multi $W/.venv/bin/torchrun --standalone --nproc_per_node $NG
$PY - $OUT <<'EOF'
import json, sys, torch
from pathlib import Path
from safetensors.torch import load_file
o = Path(sys.argv[1])
la = [json.loads(l)["loss"] for l in open(o / "one/train_log.jsonl")]
lb = [json.loads(l)["loss"] for l in open(o / "multi/train_log.jsonl")]
a = load_file(o / "one/adapter_step2/adapter_model.safetensors")
b = load_file(o / "multi/adapter_step2/adapter_model.safetensors")
# LoRA B starts at zero, so after 2 steps the B matrices hold the whole update: compare those
ka = sorted(k for k in a if "lora_B" in k)
va = torch.cat([a[k].float().flatten() for k in ka]); vb = torch.cat([b[k].float().flatten() for k in ka])
cos = torch.nn.functional.cosine_similarity(va, vb, dim=0).item()
rel = ((va - vb).norm() / va.norm()).item()
ok = cos > 0.99 and all(abs(x - y) < 0.01 for x, y in zip(la, lb))
res = {"loss_one": la, "loss_multi": lb, "lora_B_cosine": round(cos, 6), "lora_B_rel_diff": round(rel, 6), "ok": ok}
(o / "dp_check.json").write_text(json.dumps(res, indent=1) + "\n")
print("DP|", res)
EOF
