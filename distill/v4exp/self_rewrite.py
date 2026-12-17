"""Experiment B (self-distillation of the teacher's labels): the base student rewrites each teacher label in
its own words, from the same frames and task, keeping the meaning; a reward judge checks that the rewrite
still matches the teacher label. Output: a labels file in the format of `--labels-cleaned` (segment_id,
label, failed), where a rewrite that the judge rejects falls back to the teacher label.

    python distill/v4exp/self_rewrite.py --train sft.jsonl --labels neon/labels.jsonl --order-end 8000 \
        --frames-root frames --out rewrite/labels.jsonl --stage rewrite --url http://127.0.0.1:8000/v1 --model base
    python distill/v4exp/self_rewrite.py ... --stage judge --url http://127.0.0.1:8010/v1 --model Qwen/Qwen3.5-4B
"""
import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import chat, parse_label, parse_match, read_jsonl  # noqa: E402
from benchmark.judge import judge_prompt  # noqa: E402
from benchmark.label import PROMPTS, build_messages, cached_frames  # noqa: E402

REWRITE = ("\nBelow is a reference label for this segment. Using the reference label as a guide, write your own "
           "label for the segment in your own words, with the same action, main object and destination/target.\n"
           "{shots}Reference label: \"{ref}\"\n"
           'Reply with ONLY JSON: {{"label": "..."}}.')
SHOT = "Example of how you phrase labels. Reference label: \"{r}\" -> your label: \"{s}\"\n"


SHOTS: dict = {}


def rows(args):
    refs = {r["segment_id"]: r for r in read_jsonl(args.labels)}
    out = []
    for r in sorted(read_jsonl(args.train), key=lambda r: r["order"]):
        ref = refs.get(r["segment_id"])
        if r["order"] < args.order_end and ref and ref.get("label") and not ref.get("failed"):
            out.append({"segment_id": r["segment_id"], "source": r["source"], "task": r["task"], "ref": ref["label"]})
    return out


def rewrite_one(args, s):
    frames = cached_frames(args.frames_root, s["segment_id"], 5)
    msgs = build_messages("egoant_raw", s["task"], frames)
    shots = "".join(SHOT.format(r=a, s=b) for a, b in SHOTS.get(s["source"], []))
    msgs[1]["content"][0]["text"] += REWRITE.format(ref=s["ref"], shots=shots)
    try:
        reply = chat(args.url, args.model, msgs, max_tokens=64, timeout=300, retries=3)
        lab = parse_label(reply["text"])[0]
    except Exception:
        lab = ""
    return {**s, "rewrite": lab or ""}


def judge_one(args, s):
    if not s["rewrite"]:
        return {**s, "same": False}
    reply = chat(args.url, args.model, [{"role": "user", "content": judge_prompt(s["ref"], s["rewrite"], s["task"])}],
                 max_tokens=64, timeout=120, retries=3, disable_thinking=True)
    return {**s, "same": bool(parse_match(reply["text"]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--order-end", type=int, default=8000)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--stage", choices=["zs", "shots", "rewrite", "judge"], required=True)
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    raw = args.out.with_name("rewrites.jsonl")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    zs = args.out.with_name("zs.jsonl"); sh = args.out.with_name("shots.json")
    if args.stage == "zs":     # the base model's own zero-shot labels for the first 600 rows
        segs = rows(args)[:600]
        def one(s):
            fr = cached_frames(args.frames_root, s["segment_id"], 5)
            try:
                return {**s, "rewrite": parse_label(chat(args.url, args.model, build_messages("egoant_raw", s["task"], fr), max_tokens=64, timeout=300, retries=3)["text"])[0] or ""}
            except Exception:
                return {**s, "rewrite": ""}
        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(one, segs))
        zs.write_text("".join(json.dumps(r) + "\n" for r in res)); print(f"ZS|{len(res)} zero-shot labels", flush=True); return
    if args.stage == "shots":  # keep the model's own labels that the judge accepts and that differ from the reference
        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(lambda s: judge_one(args, s), read_jsonl(zs)))
        pick: dict = {}
        for r in res:
            if r["same"] and r["rewrite"].strip().lower() != r["ref"].strip().lower() and len(pick.setdefault(r["source"], [])) < 3:
                pick[r["source"]].append([r["ref"], r["rewrite"]])
        sh.write_text(json.dumps(pick, indent=1)); print("SHOTS|" + json.dumps({k: len(v) for k, v in pick.items()}), flush=True); return
    if sh.exists():
        SHOTS.update({k: [tuple(x) for x in v] for k, v in json.loads(sh.read_text()).items()})
    if args.stage == "rewrite":
        segs = rows(args)
        with ThreadPoolExecutor(args.workers) as ex:
            res = list(ex.map(lambda s: rewrite_one(args, s), segs))
        raw.write_text("".join(json.dumps(r) + "\n" for r in res))
        print(f"REWRITE|{len(res)} segments, {sum(1 for r in res if r['rewrite'])} with a rewrite", flush=True)
        return
    res = read_jsonl(raw)
    with ThreadPoolExecutor(args.workers) as ex:
        res = list(ex.map(lambda s: judge_one(args, s), res))
    raw.write_text("".join(json.dumps(r) + "\n" for r in res))
    kept = sum(r["same"] for r in res)
    changed = sum(r["same"] and r["rewrite"].strip().lower() != r["ref"].strip().lower() for r in res)
    with args.out.open("w") as f:
        for r in res:
            f.write(json.dumps({"segment_id": r["segment_id"], "label": r["rewrite"] if r["same"] else r["ref"],
                                "failed": False, "rewritten": r["same"]}) + "\n")
    starts = lambda key: sum(1 for r in res if (r["rewrite"] if key == "new" and r["same"] else r["ref"]).lower()
                             .startswith(("pick", "grasp", "grab"))) / max(1, len(res))
    print(f"JUDGE|{len(res)} segments: {kept} rewrites kept ({kept / max(1, len(res)):.1%}), {changed} differ "
          f"from the teacher text; pick/grasp/grab starts: teacher {starts('ref'):.1%} -> new {starts('new'):.1%}",
          flush=True)


if __name__ == "__main__":
    main()
