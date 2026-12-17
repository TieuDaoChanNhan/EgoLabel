"""Smoke test: for a few SFT rows, is the generation prompt (what GRPO and vLLM serving start from) an exact
token prefix of the training sequence, and does the answer span start right after it?

    python distill/v3/smoke/prefix_check.py --model-dir <dir> --rows sft.jsonl --labels labels.jsonl \
        --frames-root <dir> --n 5 --out prefix_check.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sft"))
from benchmark.common import read_jsonl  # noqa: E402
from data import answer_start, build_eval_messages, build_train_messages, load_frames  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(args.model_dir)
    labels = {r["segment_id"]: r["label"] for r in read_jsonl(args.labels)}
    im_start = proc.tokenizer.convert_tokens_to_ids("<|im_start|>")
    skip = proc.tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    results = []
    for r in read_jsonl(args.rows):
        if r["segment_id"] not in labels:
            continue
        frames = load_frames(args.frames_root, r["segment_id"])
        if not frames:
            continue
        kw = dict(tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
        train = proc.apply_chat_template(build_train_messages(r["task"], frames, labels[r["segment_id"]]), **kw)["input_ids"][0].tolist()
        gen = proc.apply_chat_template(build_eval_messages(r["task"], frames), add_generation_prompt=True, **kw)["input_ids"][0].tolist()
        a0 = answer_start(__import__("torch").tensor(train), im_start, skip)
        results.append({"segment_id": r["segment_id"], "prefix_ok": train[:len(gen)] == gen, "answer_start": a0,
                        "gen_prompt_len": len(gen), "answer_start_ok": a0 == len(gen),
                        "gen_prompt_tail": proc.tokenizer.decode(gen[-8:]), "answer_text": proc.tokenizer.decode(train[a0:])})
        if len(results) >= args.n:
            break
    ok = all(x["prefix_ok"] and x["answer_start_ok"] for x in results) and bool(results)
    json.dump({"ok": ok, "rows": results}, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"PREFIX|ok={ok} n={len(results)}", flush=True)
    for x in results[:2]:
        print("PREFIX|" + json.dumps({k: x[k] for k in ("prefix_ok", "answer_start_ok", "gen_prompt_tail", "answer_text")}, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
