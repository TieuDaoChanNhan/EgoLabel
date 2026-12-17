"""Pre-flight check, run once per model size before SFT training starts: does the training-side
HF processor tokenize the exact same conversation (egoant_raw system/user text + Step 0's 5
frames) into the same number of prompt tokens as the live vLLM server serving the same model?
Uses `benchmark.label.build_messages` (imported unmodified) for the vLLM-side request, so the
serving-side payload is byte-identical to how `benchmark/label.py` and the zero-shot runs call
the model.

    python check_token_match.py --model-dir <dir> --served-name <name> \
        --base-url http://127.0.0.1:8010/v1 --rows train.jsonl --frames-root <dir>/step0_frames \
        --n 5 --seed 0 --out token_check.json
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import chat, read_jsonl  # noqa: E402
from benchmark.label import build_messages as build_vllm_messages  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from data import build_eval_messages, load_frames  # noqa: E402


def read_raw_frames(frames_root: Path, segment_id: str, n: int = 5) -> list[bytes]:
    seg_dir = frames_root / segment_id
    paths = [seg_dir / f"{i}.jpg" for i in range(n)]
    if not all(p.exists() for p in paths):
        return []
    return [p.read_bytes() for p in paths]


def hf_prompt_tokens(processor, task: str, frames: list[Any]) -> dict[str, Any]:
    """`add_generation_prompt=True` so the HF-side prompt ends with the same
    '<|im_start|>assistant\\n' priming suffix vLLM appends before generating -- without it the
    HF count comes out exactly 3 tokens short, regardless of image size (that gap is the missing
    suffix, not an image-tokenization difference)."""
    messages = build_eval_messages(task, frames)
    batch = processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt",
                                           add_generation_prompt=True, enable_thinking=False)
    result: dict[str, Any] = {"n_tokens": int(batch["input_ids"].shape[1])}
    if "image_grid_thw" in batch:
        result["image_grid_thw"] = batch["image_grid_thw"].tolist()
    return result


def vllm_prompt_tokens(base_url: str, served_name: str, task: str, raw_frames: list[bytes]) -> int | None:
    messages = build_vllm_messages("egoant_raw", task, raw_frames)
    reply = chat(base_url, served_name, messages, max_tokens=1, timeout=120, retries=3)
    return reply["usage"].get("prompt_tokens")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--served-name", required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8010/v1")
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(args.model_dir)
    rows = read_jsonl(args.rows)
    sample = random.Random(args.seed).sample(rows, min(args.n, len(rows)))

    results = []
    for r in sample:
        frames_pil = load_frames(args.frames_root, r["segment_id"])
        raw_frames = read_raw_frames(args.frames_root, r["segment_id"])
        if not frames_pil or not raw_frames:
            print(f"TOKEN_CHECK|{r['segment_id']} skipped: missing frames")
            continue
        hf = hf_prompt_tokens(processor, r["task"], frames_pil)
        vllm_n = vllm_prompt_tokens(args.base_url, args.served_name, r["task"], raw_frames)
        match = hf["n_tokens"] == vllm_n
        row = {"segment_id": r["segment_id"], "hf_tokens": hf["n_tokens"], "vllm_tokens": vllm_n,
               "match": match, "image_grid_thw": hf.get("image_grid_thw")}
        results.append(row)
        print(f"TOKEN_CHECK|{r['segment_id']} hf={hf['n_tokens']} vllm={vllm_n} match={match} "
              f"image_grid_thw={hf.get('image_grid_thw')}")

    all_match = bool(results) and all(x["match"] for x in results)
    print(f"TOKEN_CHECK|all_match={all_match} n={len(results)}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"results": results, "all_match": all_match}, indent=2) + "\n", encoding="utf-8")
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
