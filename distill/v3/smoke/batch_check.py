"""Checks that batching changes speed, not the result.

SFT: the gradient of one effective batch (16 samples) with --micro-batch 1 vs N, and the per-sample losses
(also against the original one-sample loss formula). GRPO: greedy labels sampled one segment at a time vs
--gen_batch N at once; the update gradient with --train_batch 1 vs G. Each part is timed (peak memory too).
LoRA dropout is off and LoRA B is set to small random values, so the gradients are deterministic and
non-trivial.

    python distill/v3/smoke/batch_check.py --model-dir <dir> --rows sft.jsonl --labels labels.jsonl \
        --grpo-rows grpo.jsonl --frames-root <frames> --out batch_check.json
"""
import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "distill" / "sft"), str(ROOT / "distill" / "rl")]
from benchmark.common import read_jsonl  # noqa: E402
from data import answer_start, build_train_messages, load_frames  # noqa: E402
import grpo  # noqa: E402
import train_lora  # noqa: E402


def grads(model):
    return torch.cat([p.grad.flatten().float() for p in model.parameters() if p.requires_grad and p.grad is not None])


def compare(a, b):
    return {"cosine": round(torch.nn.functional.cosine_similarity(a, b, dim=0).item(), 6),
            "rel_norm_diff": round(((a - b).norm() / a.norm()).item(), 6)}


def timed(fn):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.time()
    out = fn()
    torch.cuda.synchronize()
    return out, round(time.time() - t, 2), round(torch.cuda.max_memory_allocated() / 2**30, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--grpo-rows", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--gen-batch", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(0)
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(args.model_dir, dtype=torch.bfloat16, device_map={"": "cuda"})
    proc = AutoProcessor.from_pretrained(args.model_dir)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, bias="none",
                                             target_modules=train_lora.LORA_TARGET_MODULES))
    for n, p in model.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
            if "lora_B" in n:
                p.data.normal_(0, 1e-3)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    im_start = proc.tokenizer.convert_tokens_to_ids("<|im_start|>")
    skip = proc.tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    res = {}

    # SFT
    labels = {r["segment_id"]: r["label"] for r in read_jsonl(args.labels) if r.get("label") and not r.get("failed")}
    msgs = []
    for r in read_jsonl(args.rows):
        fr = load_frames(args.frames_root, r["segment_id"])
        if fr and r["segment_id"] in labels:
            msgs.append(build_train_messages(r["task"], fr, labels[r["segment_id"]]))
        if len(msgs) == 16:
            break
    model.train()
    proc.tokenizer.padding_side = "right"
    sft = {}
    for mb in (1, args.micro_batch, 1):  # 1 twice: the second run gives the timing without warm-up
        def run():
            model.zero_grad(set_to_none=True)
            ls = []
            for c in range(0, 16, mb):
                l = train_lora.sample_losses(model, proc, msgs[c:c + mb], im_start, skip)
                (l.sum() / 16).backward()
                ls += l.tolist()
            return ls
        ls, sec, mem = timed(run)
        sft[mb] = (ls, grads(model), sec, mem)
    # the original one-sample formula, first sample
    b = proc.apply_chat_template(msgs[0], tokenize=True, return_dict=True, return_tensors="pt", enable_thinking=False)
    a0 = answer_start(b["input_ids"][0], im_start, skip)
    n_ans = b["input_ids"].shape[1] - a0
    b = {k: v.to("cuda") for k, v in b.items()}
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        lg = model(**b, logits_to_keep=n_ans + 1).logits[:, :-1].float()
    old = torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), b["input_ids"][:, a0:].reshape(-1)).item()
    l1, g1, _, _ = sft[1]
    lb, gb, sb, mb_mem = sft[args.micro_batch]
    res["sft"] = {"micro_batch": args.micro_batch, "old_formula_loss_diff": round(abs(old - l1[0]), 6),
                  "max_loss_diff": round(max(abs(x - y) for x, y in zip(l1, lb)), 6), **compare(g1, gb),
                  "sec_per_16": {"1": sft[1][2], str(args.micro_batch): sb},
                  "peak_gib": {"1": sft[1][3], str(args.micro_batch): mb_mem}}
    print("CHECK|sft", res["sft"], flush=True)

    # GRPO
    segs = [{"segment_id": r["segment_id"], "prompt_task": r["task"]} for r in read_jsonl(args.grpo_rows)
            if load_frames(args.frames_root, r["segment_id"])][:args.gen_batch]
    eos = {proc.tokenizer.convert_tokens_to_ids("<|im_end|>"), proc.tokenizer.eos_token_id}
    model.eval()

    def greedy(batch):
        inp = grpo.prompt_inputs(proc, batch, args.frames_root, "cuda")
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            g = model.generate(**inp, do_sample=False, max_new_tokens=48)
        return [proc.tokenizer.decode(x, skip_special_tokens=True) for x in g[:, inp["input_ids"].shape[1]:]]
    one = [greedy([s])[0] for s in segs]
    many = greedy(segs)
    gargs = SimpleNamespace(temperature=1.0, group=8, max_new_tokens=48)
    _, t1, m1 = timed(lambda: [grpo.sample_answers(model, grpo.prompt_inputs(proc, [s], args.frames_root, "cuda"), gargs, eos)
                               for s in segs])
    answers, tn, mn = timed(lambda: grpo.sample_answers(model, grpo.prompt_inputs(proc, segs, args.frames_root, "cuda"),
                                                        gargs, eos))
    res["grpo_gen"] = {"gen_batch": args.gen_batch, "greedy_same": sum(a == b for a, b in zip(one, many)), "of": len(segs),
                       "greedy_one": one, "greedy_batched": many, "sec_G8": {"1": t1, str(args.gen_batch): tn},
                       "peak_gib": {"1": m1, str(args.gen_batch): mn}}
    print("CHECK|grpo_gen", {k: v for k, v in res["grpo_gen"].items() if not k.startswith("greedy_")},
          "greedy_same", res["grpo_gen"]["greedy_same"], flush=True)

    model.train()
    inp = grpo.prompt_inputs(proc, [segs[0]], args.frames_root, "cuda")
    items = [(a, (1.0 if i % 2 else -1.0) * (0.5 + 0.1 * i)) for i, a in enumerate(answers[:8]) if a]
    tr = {}
    for tb in (1, len(items), 1):
        def run():
            model.zero_grad(set_to_none=True)
            for c in range(0, len(items), tb):
                grpo.policy_backward(model, inp, items[c:c + tb], 1.0 / 48 / 32)
        _, sec, mem = timed(run)
        tr[tb] = (grads(model), sec, mem)
    res["grpo_train"] = {"train_batch": len(items), **compare(tr[1][0], tr[len(items)][0]),
                         "sec": {"1": tr[1][1], str(len(items)): tr[len(items)][1]},
                         "peak_gib": {"1": tr[1][2], str(len(items)): tr[len(items)][2]}}
    print("CHECK|grpo_train", res["grpo_train"], flush=True)
    args.out.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
