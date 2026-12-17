"""Smoke test: time GRPO-style rollouts on a vLLM server (8 samples per segment, temperature 1.0, 48 new
tokens, thinking off), all segments of one step sent at once, to compare with HF `generate` in grpo.py.

    python distill/v3/smoke/rollout_time.py --base-url http://127.0.0.1:8000/v1 --model smoke \
        --rows grpo.jsonl --frames-root <dir> --segments 12 --repeats 3 --out rollout_time.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "sft"))
from benchmark.common import read_jsonl  # noqa: E402
from benchmark.label import build_messages  # noqa: E402
from check_token_match import read_raw_frames  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=Path, required=True)
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--segments", type=int, default=12)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    segs = []
    for r in read_jsonl(args.rows):
        fr = read_raw_frames(args.frames_root, r["segment_id"])
        if fr:
            segs.append((r, fr))
        if len(segs) >= args.segments * args.repeats:
            break

    def one(item):
        r, fr = item
        payload = {"model": args.model, "messages": build_messages("egoant_raw", r["task"], fr), "n": 8,
                   "temperature": 1.0, "top_p": 1.0, "max_tokens": 48, "chat_template_kwargs": {"enable_thinking": False}}
        x = requests.post(args.base_url.rstrip("/") + "/chat/completions", json=payload, timeout=600)
        x.raise_for_status()
        return [c["message"]["content"] for c in x.json()["choices"]]

    times, example = [], None
    with ThreadPoolExecutor(max_workers=args.segments) as pool:
        for k in range(args.repeats):
            batch = segs[k * args.segments:(k + 1) * args.segments]
            t = time.time()
            outs = list(pool.map(one, batch))
            times.append(round(time.time() - t, 2))
            example = example or outs[0][:3]
    res = {"segments_per_step": args.segments, "samples_per_segment": 8, "seconds_per_step": times, "example": example}
    json.dump(res, open(args.out, "w"), indent=1, ensure_ascii=False)
    print("ROLLOUT|" + json.dumps(res, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
