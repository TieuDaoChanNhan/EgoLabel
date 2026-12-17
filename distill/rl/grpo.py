"""Short GRPO run on top of the cleaned SFT adapter, with a judge as the reward.

Same structure as egolabel_kit/train_grpo.py (Dr. GRPO, one update per batch, no KL); what
changes is the task (one label per segment, 5 frames, prompt `egoant_raw`) and the reward:

  R = 1   if the reply is valid JSON and the reward judge says its label matches the segment's
          reference label (the teacher-cleaned label), with the rubric of benchmark/judge.py
  R = 0   otherwise

GRPO: sample G labels per segment, advantage = R - mean(R) inside the group (no division by the
std), loss = -advantage * sum of the label's token log-probs / max_new_tokens (Dr. GRPO, Liu et
al. 2025: no bias toward longer or shorter answers). One update per batch, so the policy ratio is
1 and no clipping is needed; no KL term. LoRA dropout is off, so sampling and training see the
same policy.

--dynamic (dynamic sampling, as in DAPO, Yu et al. 2025): a segment whose G labels all get the same
reward gives no gradient; instead of wasting that slot, it is skipped and the next segment is
tried, until --segments_per_step segments with a signal are found (at most --max_tries per step).
Skipped segments are never reused. Without --dynamic, each step uses exactly the next
--segments_per_step segments, signal or not.

Segments are read in `order` (not sampled), so a run can be resumed exactly: every checkpoint in
--save_steps, and a rolling resume_step<N>/ every --resume_every steps, keep the optimizer, the
step, the position in the segment list and the random state.

Usage:
  python distill/rl/grpo.py --model_dir <Qwen3-VL-4B dir> --sft_adapter <cleaned 12k adapter> \
      --train train_pool.jsonl --labels labels_cleaned.jsonl --order_start 12000 --order_end 24000 \
      --frames_root <frames> --out_dir runs/grpo --judge_url http://127.0.0.1:8010/v1 \
      --judge_model Qwen/Qwen3.5-4B --steps 240 --save_steps 80,160,240
  ... --dynamic                                    # skip segments without a signal
  ... --resume_from runs/grpo/resume_step100      # continue an interrupted run
"""
import argparse
import json
import os
import random
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))
from benchmark.common import chat, parse_label, parse_match, read_jsonl  # noqa: E402
from benchmark.judge import judge_prompt  # noqa: E402
from benchmark.label import NO_TASK  # noqa: E402
from data import build_eval_messages, load_frames  # noqa: E402
from dist_util import all_reduce_grads, finish, setup  # noqa: E402
import torch.distributed as dist  # noqa: E402


def load_segments(args):
    """Segments in [order_start, order_end) that have a reference label, sorted by order."""
    refs = {r["segment_id"]: r for r in read_jsonl(args.labels)}
    segs = []
    for r in sorted(read_jsonl(args.train), key=lambda r: r["order"]):
        ref = refs.get(r["segment_id"])
        if args.order_start <= r["order"] < args.order_end and ref and ref.get("label") and not ref.get("failed"):
            # distill-v3 --task_dropout: the policy sees `not given` on flagged rows; the judge always
            # gets the real task.
            shown = NO_TASK if args.task_dropout and r.get("task_dropped") else r["task"]
            segs.append({"segment_id": r["segment_id"], "task": r["task"], "prompt_task": shown,
                         "reference": ref["label"]})
    return segs


def judge(args, reference, label, task):
    """1.0 if the reward judge says `label` matches `reference`, else 0.0."""
    reply = chat(args.judge_url, args.judge_model, [{"role": "user", "content": judge_prompt(reference, label, task)}],
                 max_tokens=64, timeout=120, retries=3, disable_thinking=True)
    return 1.0 if parse_match(reply["text"]) else 0.0


def prompt_inputs(processor, segs, frames_root, device):
    """Generation prompts of `segs` (left-padded when there are several, so that generation continues
    every row from its last token)."""
    msgs = []
    for s in segs:
        frames = load_frames(frames_root, s["segment_id"])
        if not frames:
            raise SystemExit(f"missing frames for {s['segment_id']}")
        msgs.append(build_eval_messages(s["prompt_task"], frames))
    processor.tokenizer.padding_side = "left"
    kw = {"padding": True} if len(msgs) > 1 else {}
    return processor.apply_chat_template(msgs if len(msgs) > 1 else msgs[0], tokenize=True, add_generation_prompt=True,
                                         return_dict=True, return_tensors="pt", enable_thinking=False, **kw).to(device)


def sample_answers(model, inputs, args, eos_ids):
    """G sampled labels per prompt row (row-major: the G labels of row 0 first), each cut after its first EOS."""
    plen = inputs["input_ids"].shape[1]
    with torch.inference_mode(), torch.autocast(device_type=model.device.type, dtype=torch.bfloat16):
        gen = model.generate(**inputs, do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                             num_return_sequences=args.group, max_new_tokens=args.max_new_tokens, use_cache=True)
    gen_ids = gen[:, plen:].tolist()
    del gen
    torch.cuda.empty_cache()  # release the generation cache before the backward passes
    answers = []
    for seq in gen_ids:
        cut = next((i + 1 for i, t in enumerate(seq) if t in eos_ids), len(seq))
        answers.append(seq[:cut])
    return answers


def policy_backward(model, inputs, items, scale):
    """Backward of -scale * sum over items of advantage * (sum of the label's token log-probs), all items of
    one segment in one forward pass. `inputs` is the segment's unpadded prompt; labels are right-padded,
    which cannot change the logits of earlier tokens (the model is causal)."""
    plen = inputs["input_ids"].shape[1]
    B, K = len(items), max(len(a) for a, _ in items)
    ans = torch.zeros((B, K), dtype=torch.long, device=model.device)
    valid = torch.zeros((B, K), dtype=torch.bool, device=model.device)
    for j, (a, _) in enumerate(items):
        ans[j, :len(a)] = torch.tensor(a, device=model.device)
        valid[j, :len(a)] = True
    batch_in = {}
    for key, val in inputs.items():
        if key == "pixel_values" or key == "image_grid_thw":
            batch_in[key] = torch.cat([val] * B)
        elif torch.is_tensor(val) and val.dim() == 2 and val.shape[1] == plen:
            # every per-token tensor (input_ids, attention mask, token types) extended to cover the label
            fill = ans if key == "input_ids" else (valid if key == "attention_mask" else torch.zeros_like(ans))
            batch_in[key] = torch.cat([val.expand(B, -1), fill.to(val.dtype)], dim=1)
        elif B == 1:
            batch_in[key] = val
        else:
            raise SystemExit(f"policy_backward: do not know how to batch input {key!r}")
    with torch.autocast(device_type=model.device.type, dtype=torch.bfloat16):
        logits = model(**batch_in, logits_to_keep=K + 1).logits[:, :-1].float()
    logp = torch.log_softmax(logits, dim=-1).gather(-1, ans.unsqueeze(-1)).squeeze(-1) * valid
    adv = torch.tensor([c for _, c in items], device=model.device, dtype=logp.dtype)
    (-(adv * logp.sum(1)).sum() * scale).backward()


def save(model, opt, step, next_seg, path):
    """Adapter plus everything needed to resume: optimizer, step, next segment, random state."""
    model.save_pretrained(path)
    torch.save({"optimizer": opt.state_dict(), "step": step, "next_seg": next_seg, "py_rng": random.getstate(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()},
               path / "trainer_state.pt")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", required=True)
    ap.add_argument("--sft_adapter", required=True, help="adapter to start from")
    ap.add_argument("--train", required=True, help="training pool (segment_id, order, task)")
    ap.add_argument("--labels", required=True, help="reference labels for the reward (teacher-cleaned)")
    ap.add_argument("--order_start", type=int, required=True)
    ap.add_argument("--order_end", type=int, required=True)
    ap.add_argument("--frames_root", type=Path, required=True)
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--judge_url", required=True)
    ap.add_argument("--judge_model", required=True)
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--segments_per_step", type=int, default=4)
    ap.add_argument("--group", type=int, default=8, help="labels sampled per segment (G)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=48)
    ap.add_argument("--gen_batch", type=int, default=1,
                    help="candidate segments sampled together (same policy, see the main loop); 1 = one at a time")
    ap.add_argument("--dynamic", action="store_true", help="skip segments whose G rewards are all equal")
    ap.add_argument("--max_tries", type=int, default=12, help="--dynamic: segments tried per step at most")
    ap.add_argument("--save_steps", default="", help="comma-separated steps whose adapter is kept, e.g. 80,160,240")
    ap.add_argument("--resume_every", type=int, default=10)
    ap.add_argument("--resume_from", type=Path, default=None)
    ap.add_argument("--vram_budget_mib", type=int, default=40000, help="leave room for the judge on the same GPU")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--task_dropout", action="store_true",
                    help="distill-v3: rows flagged task_dropped show the policy 'not given' instead of the task")
    args = ap.parse_args()
    # torchrun: every rank holds the policy; candidates are sampled on all ranks at once, each segment with a
    # signal is trained on the rank that sampled it, and the gradients are summed before the step.
    world, rank, local = setup()
    save_steps = {int(s) for s in args.save_steps.split(",") if s.strip()} | {args.steps}
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    segs = load_segments(args)
    if len(segs) < args.steps * args.segments_per_step:
        raise SystemExit(f"only {len(segs)} segments with a reference label; need {args.steps * args.segments_per_step}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda"
    total = torch.cuda.get_device_properties(local).total_memory / 2**20
    torch.cuda.set_per_process_memory_fraction(min(0.95, args.vram_budget_mib / total), local)
    base = AutoModelForImageTextToText.from_pretrained(args.model_dir, dtype=torch.bfloat16, device_map={"": local})
    processor = AutoProcessor.from_pretrained(args.model_dir)
    tok = processor.tokenizer
    eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    model = PeftModel.from_pretrained(base, args.resume_from or args.sft_adapter, is_trainable=True)
    for p in model.parameters():  # keep the trainable LoRA weights in fp32
        if p.requires_grad:
            p.data = p.data.float()
    for m in model.modules():  # no dropout: the policy that samples is the policy that is trained
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    start, next_seg = 0, 0
    if args.resume_from:
        state = torch.load(args.resume_from / "trainer_state.pt", map_location="cpu", weights_only=False)
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        next_seg = state.get("next_seg", start * args.segments_per_step)
        random.setstate(state["py_rng"])
        torch.set_rng_state(state["torch_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        print(f"resumed from {args.resume_from} at step {start}", flush=True)
    if world > 1:  # each rank samples its own labels
        torch.manual_seed(args.seed + 1000 * rank + start)
    if rank == 0:
        # Logs: drop rows written after the checkpoint we resume from.
        for name in ("train_log.jsonl", "samples.jsonl"):
            f = args.out_dir / name
            if f.exists():
                rows = [r for r in read_jsonl(f) if r["step"] <= start]
                f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        log = open(args.out_dir / "train_log.jsonl", "a", encoding="utf-8")
        samples = open(args.out_dir / "samples.jsonl", "a", encoding="utf-8")
    else:
        log, samples = open(os.devnull, "w"), open(os.devnull, "w")

    t0 = time.time()
    pool = ThreadPoolExecutor(max_workers=32)
    max_tries = args.max_tries if args.dynamic else args.segments_per_step
    for step in range(start + 1, args.steps + 1):
        rewards_all, words, n_json, n_updates, n_signal, n_tried = [], [], 0, 0, 0, 0
        t_gen = t_judge = t_train = 0.0  # seconds per phase, logged only
        opt.zero_grad(set_to_none=True)
        while n_signal < args.segments_per_step and n_tried < max_tries:
            # Candidates are sampled gen_batch at a time. The policy only changes at opt.step(), after the
            # loop, so this samples from the same policy as one segment at a time; candidates left over once
            # enough have a signal are not consumed (not logged, next_seg not moved past them), exactly as if
            # they had never been tried.
            k = min(args.gen_batch * world, max_tries - n_tried, len(segs) - next_seg)
            if k <= 0:
                raise SystemExit(f"ran out of segments at step {step}")
            cand = segs[next_seg:next_seg + k]
            mine = list(range(rank, k, world))  # this rank samples candidates rank, rank + world, ...

            # 1) sample G labels per candidate with the current policy
            model.eval()
            ta = time.time()
            answers_m = sample_answers(model, prompt_inputs(processor, [cand[i] for i in mine], args.frames_root,
                                                            model.device), args, eos_ids) if mine else []
            t_gen += time.time() - ta
            ta = time.time()
            # 2) reward: valid JSON, then the judge (all labels of all candidates at once)
            parsed_m = [parse_label(tok.decode(a, skip_special_tokens=True)) for a in answers_m]
            futures = [pool.submit(judge, args, cand[mine[i // args.group]]["reference"], label,
                                   cand[mine[i // args.group]]["task"])
                       if ok and label else None for i, (label, ok) in enumerate(parsed_m)]
            rs_m = [f.result() if f else 0.0 for f in futures]
            t_judge += time.time() - ta
            G = args.group
            got = {i: (answers_m[x * G:(x + 1) * G], parsed_m[x * G:(x + 1) * G], rs_m[x * G:(x + 1) * G])
                   for x, i in enumerate(mine)}
            if world > 1:  # every rank gets every candidate's labels and rewards, in order
                parts = [None] * world
                dist.all_gather_object(parts, got)
                got = {i: v for part in parts for i, v in part.items()}

            for j, seg in enumerate(cand):
                if n_signal >= args.segments_per_step:
                    break
                next_seg += 1
                n_tried += 1
                answers, parsed, rs = got[j]
                rewards_all += rs
                n_json += sum(ok for _, ok in parsed)
                words += [len(label.split()) for label, _ in parsed]
                for (label, ok), r in zip(parsed, rs):
                    samples.write(json.dumps({"step": step, "segment_id": seg["segment_id"], "reference": seg["reference"],
                                              "label": label, "json_ok": ok, "reward": r}, ensure_ascii=False) + "\n")
                if len(set(rs)) == 1:  # all labels got the same reward: no learning signal
                    continue
                n_signal += 1
                mu = sum(rs) / len(rs)

                # 3) policy-gradient update, one label at a time (batching them was no faster on an A100)
                items = [(a, r - mu) for a, r in zip(answers, rs) if a and r != mu]
                n_updates += len(items)
                if j % world != rank:  # trained on the rank that sampled it
                    continue
                ta = time.time()
                model.train()
                inputs = prompt_inputs(processor, [seg], args.frames_root, model.device)
                for item in items:
                    policy_backward(model, inputs, [item], 1.0 / args.max_new_tokens / (args.group * args.segments_per_step))
                t_train += time.time() - ta
        if n_updates:
            all_reduce_grads(params, world)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        samples.flush()

        rec = {"step": step, "of": args.steps, "reward": round(sum(rewards_all) / len(rewards_all), 4),
               "json_ok": round(n_json / len(rewards_all), 4), "words": round(sum(words) / len(words), 2),
               "segments": n_tried, "with_signal": n_signal, "updated": n_updates, "elapsed_min": round((time.time() - t0) / 60, 1),
               "gen_s": round(t_gen, 1), "judge_s": round(t_judge, 1), "train_s": round(t_train, 1)}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(rec, flush=True)

        if rank != 0:
            pass
        elif step in save_steps:
            save(model, opt, step, next_seg, args.out_dir / f"adapter_step{step}")
        elif step % args.resume_every == 0:  # keep only the latest rolling checkpoint
            tmp = args.out_dir / f".resume_step{step}"
            save(model, opt, step, next_seg, tmp)
            for old in args.out_dir.glob("resume_step*"):
                shutil.rmtree(old)
            tmp.rename(args.out_dir / f"resume_step{step}")

    finish(world)
    print(f"done: {args.out_dir / f'adapter_step{args.steps}'}", flush=True)


if __name__ == "__main__":
    main()
