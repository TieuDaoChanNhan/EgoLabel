"""Make a 4-bit (NF4) copy of nvidia/Flora-Captioner that fits one 24 GB GPU.

For pipeline checks only: results from this copy are not comparable with full-precision runs and
are not reported.

The release is FP32: 109 GB in 11 shards, validated by NVIDIA on an 80 GB GPU. NVIDIA's loader
casts it to bf16 and keeps only the GDN parameters A_log / dt_bias in FP32. This script goes one
step further, offline and shard by shard, so the 109 GB never sit on disk:

  1. download one FP32 shard into a RAM-backed staging dir (/dev/shm, ~10 GB at a time);
  2. language-model Linear weights -> bf16 -> NF4 4-bit (bitsandbytes, block 64, double quant),
     stored in the layout transformers reads as a pre-quantized bitsandbytes checkpoint;
     the set of 4-bit layers is decided by transformers' own bnb quantizer on an empty model;
  3. vision encoder (model.visual.*), lm_head, embeddings, norms, conv -> bf16;
     A_log / dt_bias -> FP32 unchanged (NVIDIA's verify_gdn checks them bit-exactly at load);
     *._extra_state -> dropped (metadata; NVIDIA's loader ignores it too);
  4. write the shard to --out, delete the FP32 copy, go on.

Output ~17 GB; config.json carries the quantization_config, so flora_native.py --mode 4bit loads it
with a plain from_pretrained. Resumable: finished shards are skipped.

    python flora_to_nf4.py --out $EXT/flora_nf4
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

REPO = "nvidia/Flora-Captioner"
REVISION = "95afc201c57aef375f158a8f9b8a1c355519088b"  # pinned in Flora's batch_utils/models.json
KEEP_FP32 = (".A_log", ".dt_bias")
SKIP_MODULES = ["model.visual", "lm_head"]  # full-path prefixes (a bare "visual" does not match here)


def quant_config():
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, bnb_4bit_quant_storage=torch.uint8,
        llm_int8_skip_modules=SKIP_MODULES, llm_int8_enable_fp32_cpu_offload=True,
    )


def four_bit_modules(config_dir: Path) -> set[str]:
    """Names of the Linear layers transformers turns into Linear4bit for this config."""
    import bitsandbytes as bnb
    import torch
    from transformers import AutoConfig, AutoModelForImageTextToText
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5PreTrainedModel
    from transformers.quantizers.quantizer_bnb_4bit import Bnb4BitHfQuantizer

    keep = set(getattr(Qwen3_5PreTrainedModel, "_keep_in_fp32_modules_strict", None) or ())
    Qwen3_5PreTrainedModel._keep_in_fp32_modules_strict = sorted(keep | {"A_log", "dt_bias"})  # = production_gdn_fix
    cfg = AutoConfig.from_pretrained(config_dir)
    with torch.device("meta"):
        model = AutoModelForImageTextToText.from_config(cfg, dtype=torch.bfloat16)
    qz = Bnb4BitHfQuantizer(quant_config(), pre_quantized=False)
    qz._process_model_before_weight_loading(model, device_map={"": 0})
    return {n for n, m in model.named_modules() if isinstance(m, bnb.nn.Linear4bit)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--flora-dir", type=Path, default=Path(os.environ.get("FLORA_HF_DIR", os.environ.get("EXT", str(Path(__file__).resolve().parent / "work")) + "/vendor/flora_hf")),
                    help="non-weight files of the release (index, config, tokenizer, processor)")
    ap.add_argument("--staging", type=Path, default=Path("/dev/shm/flora_fp32_staging"))
    args = ap.parse_args()

    import torch
    import bitsandbytes.functional as F
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from safetensors.torch import save_file

    lin4 = four_bit_modules(args.flora_dir)
    index = json.loads((args.flora_dir / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = index["weight_map"]
    missing = [n for n in lin4 if n + ".weight" not in weight_map]
    if missing:
        raise SystemExit(f"4-bit layers without a checkpoint weight: {missing[:5]}")
    shards = sorted(set(weight_map.values()))
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"NF4|{len(lin4)} layers to 4-bit, {len(shards)} shards, "
          f"{shutil.disk_usage(args.out).free / 1e9:.0f} GB free at {args.out}", flush=True)

    new_map: dict[str, str] = {}
    for i, shard in enumerate(shards, 1):
        dst = args.out / shard
        done_keys = args.out / (shard + ".keys.json")
        if dst.exists() and done_keys.exists():
            new_map.update({k: shard for k in json.loads(done_keys.read_text())})
            print(f"NF4|{i}/{len(shards)} {shard} exists, skipped", flush=True)
            continue
        t0 = time.time()
        args.staging.mkdir(parents=True, exist_ok=True)
        src = Path(hf_hub_download(REPO, shard, revision=REVISION, local_dir=args.staging))
        out: dict[str, torch.Tensor] = {}
        n4 = 0
        with safe_open(str(src), framework="pt", device="cpu") as f:
            for k in f.keys():
                if k.endswith("._extra_state"):
                    continue
                t = f.get_tensor(k)
                if k.endswith(KEEP_FP32):
                    out[k] = t.to(torch.float32)
                elif k.endswith(".weight") and k[: -len(".weight")] in lin4:
                    packed, state = F.quantize_4bit(t.to(torch.bfloat16).contiguous(), blocksize=64,
                                                    compress_statistics=True, quant_type="nf4",
                                                    quant_storage=torch.uint8)
                    out[k] = packed
                    for sk, sv in state.as_dict(packed=True).items():
                        out[f"{k}.{sk}"] = sv
                    n4 += 1
                elif t.is_floating_point():
                    out[k] = t.to(torch.bfloat16)
                else:
                    out[k] = t
                del t
        tmp = dst.with_name(dst.name + ".tmp")
        save_file(out, str(tmp), metadata={"format": "pt"})
        tmp.replace(dst)
        done_keys.write_text(json.dumps(sorted(out)))
        new_map.update({k: shard for k in out})
        src.unlink()
        print(f"NF4|{i}/{len(shards)} {shard}: {n4} layers 4-bit, {dst.stat().st_size / 1e9:.2f} GB, "
              f"{time.time() - t0:.0f}s", flush=True)
        del out

    for p in args.flora_dir.iterdir():  # tokenizer, processor, chat template, batch_utils, ...
        if p.name in ("model.safetensors.index.json", "config.json") or p.suffix == ".safetensors":
            continue
        (shutil.copytree(p, args.out / p.name, dirs_exist_ok=True) if p.is_dir() else shutil.copy2(p, args.out / p.name))
    cfg = json.loads((args.flora_dir / "config.json").read_text())
    cfg["quantization_config"] = quant_config().to_dict()
    cfg["dtype"] = "bfloat16"
    if "text_config" in cfg:
        cfg["text_config"]["dtype"] = "bfloat16"
    (args.out / "config.json").write_text(json.dumps(cfg, indent=2))
    meta = dict(index.get("metadata", {}))
    meta["note"] = f"NF4 copy of {REPO}@{REVISION}: LM Linear 4-bit, visual/lm_head bf16, A_log/dt_bias FP32"
    (args.out / "model.safetensors.index.json").write_text(json.dumps({"metadata": meta, "weight_map": new_map}, indent=1))
    for k in args.out.glob("*.keys.json"):
        k.unlink()
    shutil.rmtree(args.staging, ignore_errors=True)
    print(f"NF4|done: {len(new_map)} tensors, {sum(p.stat().st_size for p in args.out.glob('*.safetensors')) / 1e9:.1f} GB",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
