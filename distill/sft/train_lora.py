"""LoRA SFT for one (model size, arm) pair: Step 0's 5 cached frames -> `{"label": "..."}`,
using the exact `egoant_raw` prompt from `benchmark/label.py` (imported unmodified). Only the
answer tokens contribute to the loss; the vision tower and projector are frozen (LoRA only
targets the language model's linear projections); one epoch over the given rows in `order`,
never shuffled.

Memory posture is deliberately conservative throughout (gradient checkpointing on, micro-batch
1, `logits_to_keep` to avoid materializing full-sequence logits, LoRA params kept in fp32,
`torch.cuda.set_per_process_memory_fraction` set to the same ~31 GB budget Step 1 used for
vLLM) -- this *is* the "gradient checkpointing + micro-batch 1" memory-saving setup,
applied from the start rather than only on an OOM retry, since it costs little on sequences this
short (5 images, not long video).

    python train_lora.py --model-dir <dir> --arm cleaned --train train.jsonl \
        --labels-cleaned labels_cleaned.jsonl \
        --order-start 0 --order-end 4000 --frames-root <dir>/step0_frames \
        --out-dir runs/sft-8b-B --vram-budget-mib 31000

Checkpoints listed in --state-samples also save the full training state (optimizer, step and RNG
states) next to the adapter, so a run can be continued with --resume-from <checkpoint dir> and a
larger --order-end. Because the learning rate is constant after warmup and rows are read in
`order`, continuing from step k is equivalent to having trained the longer run from the start.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import read_jsonl  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark.label import NO_TASK  # noqa: E402
from dist_util import all_reduce_grads, all_reduce_sum, broadcast_params, finish, gpus_per_rank, setup  # noqa: E402
from data import answer_start, build_train_messages, load_frames  # noqa: E402
from rows import dropped_segment_ids, load_label_lookup, rows_for_arm, usable_segment_ids  # noqa: E402
from schedule import checkpoint_steps, warmup_then_constant_lr  # noqa: E402

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = float(os.environ.get("EGOLABEL_LORA_DROPOUT", "0.05"))  # override only for the data-parallel check
LORA_TARGET_MODULES = (r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
                       # Qwen3.5 Gated DeltaNet layers (absent from Qwen3-VL, so no effect there)
                       r"|.*language_model.*\.linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)")
# distill-v3 --vision-lora: also the vision encoder's attention and MLP layers and the projectors (merger,
# deepstack mergers) of Qwen3-VL. The patch embedding (a Conv3d) is left frozen.
VISION_TARGET_MODULES = (r".*visual\.(blocks\.\d+\.(attn\.(qkv|proj)|mlp\.(linear_fc1|linear_fc2))"
                         r"|merger\.(linear_fc1|linear_fc2)|deepstack_merger_list\.\d+\.(linear_fc1|linear_fc2))")


def target_modules(vision: bool) -> str:
    return f"(?:{LORA_TARGET_MODULES})|(?:{VISION_TARGET_MODULES})" if vision else LORA_TARGET_MODULES


def apply_task_dropout(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """distill-v3: rows flagged `task_dropped` (fixed per segment, see distill/data/split_v3.py) get the
    task line `not given`, the same wording as EgoLabel-Bench's no-task mode. Labels are unchanged."""
    return [{**r, "task": NO_TASK} if r.get("task_dropped") else r for r in rows]


def build_rows(args: argparse.Namespace) -> tuple[list[dict[str, Any]], list[str]]:
    train_rows = [r for r in read_jsonl(args.train) if args.order_start <= r["order"] < args.order_end]
    label_lookups = {"cleaned": load_label_lookup(args.labels_cleaned)} if args.labels_cleaned else {}
    if args.arm == "cleaned" and not label_lookups:
        raise SystemExit("arm cleaned needs its label file (--labels-cleaned)")
    usable = usable_segment_ids(train_rows, label_lookups)
    dropped = dropped_segment_ids(train_rows, usable)
    rows = rows_for_arm(train_rows, usable, args.arm, label_lookups)
    if getattr(args, "task_dropout", False):
        rows = apply_task_dropout(rows)
    return rows, dropped


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--arm", required=True, choices=["human", "cleaned"],
                    help="human (original labels) or cleaned (teacher-cleaned labels)")
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--labels-cleaned", type=Path, default=None,
                    help="teacher-cleaned labels; needed for arm cleaned, and for arm human so both arms "
                         "train on the same segments")
    ap.add_argument("--order-start", type=int, default=0)
    ap.add_argument("--order-end", type=int, default=4000)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup-frac", type=float, default=0.03)
    ap.add_argument("--warmup-steps", type=int, default=None,
                     help="fixed warmup step count, overriding --warmup-frac (Step 3 uses 8, "
                          "matching Step 2 pilot's round(0.03*250))")
    ap.add_argument("--effective-batch", type=int, default=16)
    ap.add_argument("--checkpoint-samples", type=int, nargs="+", default=[1000, 2000, 4000])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--vram-budget-mib", type=float, default=31000)
    ap.add_argument("--state-samples", type=int, nargs="*", default=None,
                     help="checkpoints (in samples) that also save optimizer/RNG state; default: the last one")
    ap.add_argument("--resume-every-samples", type=int, default=0,
                    help="also keep a rolling resume_step<N>/ (adapter + trainer state) every this many samples, "
                         "so an interrupted run loses little; only the latest one is kept")
    ap.add_argument("--resume-from", type=Path, default=None,
                     help="checkpoint dir with an adapter and trainer_state.pt to continue from")
    ap.add_argument("--reseed", action="store_true",
                    help="after --resume-from, seed the RNGs from --seed instead of restoring them (a new run "
                         "continued from another run's checkpoint, e.g. the Stage 2 control)")
    ap.add_argument("--task-dropout", action="store_true",
                    help="distill-v3: replace the task of rows flagged task_dropped with 'not given'")
    ap.add_argument("--vision-lora", action="store_true",
                    help="distill-v3: also put LoRA on the vision encoder and projectors")
    args = ap.parse_args()

    random.seed(args.seed)
    import torch

    torch.manual_seed(args.seed)
    world, rank, local = setup()  # torchrun: data parallel, each rank takes every world-th sample of a batch
    if args.effective_batch % world:
        raise SystemExit("--effective-batch must be a multiple of the number of GPUs")

    rows, dropped = build_rows(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        (args.out_dir / "dropped_segments.json").write_text(json.dumps(dropped, indent=2) + "\n")
    n_no_task = sum(r["task"] == NO_TASK for r in rows)
    print(f"RUN|arm={args.arm} rows={len(rows)} dropped={len(dropped)} no_task_rows={n_no_task} "
          f"vision_lora={args.vision_lora}", flush=True)
    if not rows:
        print("RUN|abort: no usable rows", flush=True)
        return 1

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        total_mib = torch.cuda.get_device_properties(local).total_memory / (1024 * 1024)
        fraction = min(0.95, args.vram_budget_mib / total_mib)
        for g in range(local, local + gpus_per_rank()):
            torch.cuda.set_per_process_memory_fraction(fraction, g)
        print(f"RUN|gpu_total_mib={total_mib:.0f} vram_budget_mib={args.vram_budget_mib} fraction={fraction:.4f}", flush=True)

    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if device == "cuda" and gpus_per_rank() > 1:   # one model copy spread over this rank's GPUs only
        weights_mib = int(args.vram_budget_mib * 0.8)  # a cap; "balanced" splits evenly, the rest is for activations
        mine = range(local, local + gpus_per_rank())
        placement = {"device_map": "balanced", "max_memory": {
            **{g: (f"{weights_mib}MiB" if g in mine else "0MiB") for g in range(torch.cuda.device_count())}, "cpu": "0MiB"}}
    else:
        placement = {"device_map": {"": local if device == "cuda" else device}}
    model = AutoModelForImageTextToText.from_pretrained(args.model_dir, dtype=torch.bfloat16, **placement)
    if gpus_per_rank() > 1:
        print(f"RUN|model spread over GPUs {sorted({str(p.device) for p in model.parameters()})}", flush=True)
    processor = AutoProcessor.from_pretrained(args.model_dir)
    im_start_id = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
    think_skip = processor.tokenizer.encode("<think>\n\n</think>\n\n", add_special_tokens=False)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.resume_from is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.resume_from, is_trainable=True)
    else:
        lora = LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT, bias="none",
                           target_modules=target_modules(args.vision_lora))
        model = get_peft_model(model, lora)
    lora_names = [n for n, _ in model.named_modules() if n.endswith(".lora_A")]
    n_vision = sum(".visual." in n for n in lora_names)
    print(f"RUN|lora_modules={len(lora_names)} vision={n_vision}", flush=True)
    if args.vision_lora and n_vision == 0:
        print("RUN|abort: --vision-lora matched no vision module", flush=True)
        return 1
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    broadcast_params(params, world)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    total_steps = len(rows) // args.effective_batch
    save_steps = set(checkpoint_steps(args.checkpoint_samples, args.effective_batch))
    save_steps.add(total_steps)
    state_steps = ({total_steps} if args.state_samples is None
                   else set(checkpoint_steps(args.state_samples, args.effective_batch)) | {total_steps})

    start_step = 0
    if args.resume_from is not None:
        state = torch.load(args.resume_from / "trainer_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        random.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"])
        if device == "cuda" and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"RUN|resumed from {args.resume_from} at step {start_step}", flush=True)
        if args.reseed:
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            print(f"RUN|reseeded with seed {args.seed}", flush=True)
    if world > 1:  # different LoRA dropout masks on each rank
        torch.manual_seed(args.seed + 1000 * rank + start_step)
    actual_warmup_steps = args.warmup_steps if args.warmup_steps is not None else max(1, round(args.warmup_frac * total_steps))
    resume_every = args.resume_every_samples // args.effective_batch if args.resume_every_samples else 0
    print(f"RUN|total_steps={total_steps} save_steps={sorted(save_steps)} warmup_steps={actual_warmup_steps}", flush=True)

    log = open(args.out_dir / "train_log.jsonl" if rank == 0 else os.devnull, "a")
    model.train()
    t0 = time.time()
    running_loss, n_in_accum = 0.0, 0
    step = start_step
    for k, r in enumerate(rows[: total_steps * args.effective_batch]):
        if k < start_step * args.effective_batch:
            continue  # already trained before --resume-from
        if k % world == rank:  # this rank's share of the batch
            frames = load_frames(args.frames_root, r["segment_id"])
            if not frames:
                print(f"RUN|abort: missing frames for {r['segment_id']} (should have been filtered out)", flush=True)
                return 1
            messages = build_train_messages(r["task"], frames, r["label"])
            batch = processor.apply_chat_template(messages, tokenize=True, return_dict=True, return_tensors="pt",
                                                  enable_thinking=False)
            a0 = answer_start(batch["input_ids"][0], im_start_id, think_skip)
            n_ans = batch["input_ids"].shape[1] - a0
            batch = {k2: v.to(model.device) for k2, v in batch.items()}
            with torch.autocast(device_type=device, dtype=torch.bfloat16):
                logits = model(**batch, logits_to_keep=n_ans + 1).logits[:, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                      batch["input_ids"][:, a0:].reshape(-1))
            if not torch.isfinite(loss):
                print(f"RUN|abort: non-finite loss ({loss.item()}) at sample {k} ({r['segment_id']})", flush=True)
                return 1
            (loss / args.effective_batch).backward()
            running_loss += loss.item()
        n_in_accum += 1

        if n_in_accum == args.effective_batch:
            for g in opt.param_groups:
                g["lr"] = warmup_then_constant_lr(step, total_steps, args.lr, args.warmup_frac, args.warmup_steps)
            all_reduce_grads(params, world)
            running_loss = all_reduce_sum(running_loss, world)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            rec = {"step": step + 1, "of": total_steps, "samples": (step + 1) * args.effective_batch,
                   "loss": round(running_loss / args.effective_batch, 4), "lr": round(opt.param_groups[0]["lr"], 8),
                   "elapsed_min": round((time.time() - t0) / 60, 2)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(f"TRAIN|{rec}", flush=True)
            running_loss, n_in_accum = 0.0, 0
            step += 1
            if rank == 0 and step in save_steps:
                ckpt = args.out_dir / f"adapter_step{step}"
                model.save_pretrained(ckpt)
                if step in state_steps:
                    torch.save({"optimizer": opt.state_dict(), "step": step,
                                "py_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                                "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None,
                                "effective_batch": args.effective_batch, "lr": args.lr,
                                "warmup_steps": actual_warmup_steps, "seed": args.seed},
                               ckpt / "trainer_state.pt")
                print(f"RUN|saved adapter_step{step}{' + trainer state' if step in state_steps else ''}", flush=True)
            elif rank == 0 and resume_every and step % resume_every == 0:
                tmp = args.out_dir / f".resume_step{step}.tmp"
                model.save_pretrained(tmp)
                torch.save({"optimizer": opt.state_dict(), "step": step,
                            "py_rng": random.getstate(), "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else None,
                            "effective_batch": args.effective_batch, "lr": args.lr,
                            "warmup_steps": actual_warmup_steps, "seed": args.seed}, tmp / "trainer_state.pt")
                tmp.rename(args.out_dir / f"resume_step{step}")
                for old in args.out_dir.glob("resume_step*"):
                    if old.name != f"resume_step{step}":
                        shutil.rmtree(old, ignore_errors=True)
                print(f"RUN|saved resume_step{step}", flush=True)

    finish(world)
    print("RUN|train_lora ok", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
