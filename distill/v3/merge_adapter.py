"""Merge a LoRA adapter into the base model and save a full model, for serving with vLLM when the adapter
also covers the vision encoder (vLLM's LoRA applies to the language model only).

    python distill/v3/merge_adapter.py --base <Qwen3-VL-4B dir> --adapter <adapter_stepN> --out <dir>

Prints `MERGE|vision_lora=<n>`: the number of LoRA modules on the vision side (0 means the adapter can be
served as a LoRA module instead).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def vision_modules(adapter: Path) -> int:
    """LoRA target modules on the vision side, read from the adapter's saved weights' names."""
    from safetensors import safe_open

    with safe_open(str(adapter / "adapter_model.safetensors"), "pt") as f:
        return sum(".visual." in k and k.endswith("lora_A.weight") for k in f.keys())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()
    n = vision_modules(args.adapter)
    print(f"MERGE|vision_lora={n}", flush=True)
    if args.check_only:
        return 0
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(args.base, dtype=torch.bfloat16, device_map={"": "cpu"})
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out, safe_serialization=True)
    AutoProcessor.from_pretrained(args.base).save_pretrained(args.out)
    for name in ("generation_config.json", "chat_template.json"):
        if (args.base / name).exists() and not (args.out / name).exists():
            (args.out / name).write_bytes((args.base / name).read_bytes())
    (args.out / "merged_from.json").write_text(json.dumps({"base": str(args.base), "adapter": str(args.adapter)}) + "\n")
    print(f"MERGE|saved {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
