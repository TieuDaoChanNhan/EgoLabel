"""Label one test set with a hosted model on Vertex AI's OpenAI-compatible endpoint.

Same input as `benchmark.label` (prompt, 5 frames, task mode, output rows); only the request differs:
the model thinks (`reasoning_effort`), so there is no temperature and the output cap includes thinking.
Used for the distill-v3 teacher, `google/gemini-4-neon` at effort medium, the teacher of the cleaned arm.

The access token is read once from stdin (`gcloud auth print-access-token | python -m benchmark.label_hosted ...`)
and kept in memory only. A token lasts about an hour; requests that fail are not written, so running
the same command again with a new token labels only what is missing.

Every reply's cost goes to <out>.costs.jsonl; no request starts once that file reaches --spend-cap.
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any

import requests

from .common import append_jsonl, parse_label, read_jsonl
from .label import build_messages, model_input, resume_rows, segment_frames

VERTEX_URL = "https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi"


def request(args: argparse.Namespace, token: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    payload = {"model": args.model, "messages": messages, "max_tokens": args.max_tokens,
               "reasoning_effort": args.effort}
    url = VERTEX_URL.format(project=args.project) + "/chat/completions"
    last = ""
    for attempt in range(1, args.retries + 1):
        try:
            r = requests.post(url, json=payload, timeout=args.timeout,
                              headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"})
            if r.status_code == 401:
                raise PermissionError("HTTP 401, token expired")
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except PermissionError:
            raise
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"[:300]
            if attempt < args.retries:
                time.sleep(min(5 * 2 ** (attempt - 1), 120))
    raise RuntimeError(last)


def label_one(seg: dict[str, Any], args: argparse.Namespace, token: str) -> tuple[dict[str, Any] | None, float, str]:
    """(row or None when no reply was produced, cost in USD, error)."""
    seg = model_input(seg, args.task_mode)
    frames = segment_frames(args.root / seg["video"], seg["start_sec"], seg["end_sec"], args.frames, args.max_side, args.quality)
    if not frames:
        return {"segment_id": seg["segment_id"], "label": "", "json_ok": False, "failed": True, "error": True,
                "raw": "no frames decoded"}, 0.0, ""
    try:
        data = request(args, token, build_messages(args.prompt, seg["task"], frames))
    except Exception as exc:
        return None, 0.0, f"{type(exc).__name__}: {exc}"[:300]
    choice = data["choices"][0]
    text = (choice.get("message") or {}).get("content") or ""
    usage = data.get("usage") or {}
    tin = int(usage.get("prompt_tokens") or 0)
    tout = int(usage.get("completion_tokens") or 0) + int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    usd = tin * args.price_in / 1e6 + tout * args.price_out / 1e6
    label, json_ok = parse_label(text)
    cut = choice.get("finish_reason") == "length"
    return {"segment_id": seg["segment_id"], "label": "" if cut else label, "json_ok": json_ok and not cut,
            "failed": cut or not label, "raw": text[:500], "finish_reason": choice.get("finish_reason"),
            "tokens_in": tin, "tokens_out": tout, "cost_usd": round(usd, 6),
            "response_model": data.get("model"), "effort": args.effort}, usd, ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="prepared test set (segments.jsonl, videos/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="google/gemini-4-neon")
    ap.add_argument("--project", required=True, help="GCP project of the Vertex endpoint")
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--max-tokens", type=int, default=32768, help="output cap, thinking included")
    ap.add_argument("--price-in", type=float, default=3.0, help="USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=15.0, help="USD per 1M output tokens, thinking included")
    ap.add_argument("--spend-cap", type=float, required=True, help="USD for this output file over all reruns")
    ap.add_argument("--prompt", default="egoant_raw")
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--task-mode", default="given", choices=("given", "none"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--retries", type=int, default=6)
    args = ap.parse_args()
    token = sys.stdin.readline().strip()
    if not token:
        ap.error("no access token on stdin")

    segments = read_jsonl(args.root / "segments.jsonl")
    if args.limit:
        segments = segments[: args.limit]
    kept = resume_rows(read_jsonl(args.out), args.model, args.prompt, args.task_mode)
    if args.out.exists():
        from .common import write_jsonl
        write_jsonl(args.out, kept)
    done_ids = {r["segment_id"] for r in kept}
    todo = [s for s in segments if s["segment_id"] not in done_ids]
    ledger = Path(str(args.out) + ".costs.jsonl")
    spent = sum(r["cost_usd"] for r in read_jsonl(ledger)) if ledger.exists() else 0.0
    print(f"LABEL|segments={len(segments)} done={len(done_ids)} todo={len(todo)} model={args.model} effort={args.effort} "
          f"task_mode={args.task_mode} spent=${spent:.2f} cap=${args.spend_cap:.2f}", flush=True)

    written = failed = no_reply = 0
    expired = False
    it = iter(todo)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        running: set = set()
        while True:
            while not expired and len(running) < args.workers and spent < args.spend_cap:
                seg = next(it, None)
                if seg is None:
                    break
                running.add(ex.submit(label_one, seg, args, token))
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                row, usd, err = fut.result()
                if row is None:
                    no_reply += 1
                    expired = expired or "401" in err
                    if no_reply <= 5 or no_reply % 50 == 0:
                        print(f"LABEL|no reply ({no_reply}): {err}", flush=True)
                    continue
                row.update(model=args.model, prompt=args.prompt, task_mode=args.task_mode)
                append_jsonl(args.out, row)
                append_jsonl(ledger, {"segment_id": row["segment_id"], "cost_usd": round(usd, 6), "t": round(time.time(), 1)})
                spent += usd
                written += 1
                failed += row["failed"]
                if written % 50 == 0:
                    print(f"LABEL|{written}/{len(todo)} failed={failed} spent=${spent:.2f}", flush=True)
    left = len(todo) - written
    print(f"LABEL|done {written}/{len(todo)} failed={failed} no_reply={no_reply} spent=${spent:.2f}"
          f"{' TOKEN EXPIRED' if expired else ''}{' SPEND CAP' if spent >= args.spend_cap and left else ''}", flush=True)
    return 0 if left == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
