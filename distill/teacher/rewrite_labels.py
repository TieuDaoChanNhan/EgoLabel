"""Teacher rewrite of the original labels into the `cleaned` labels, reading the 5-frame JPEG cache
(`distill/data/extract_frames.py`'s frames-root). Same call contract as benchmark/label.py
(temperature 0, thinking disabled, retried only on network/HTTP errors, non-JSON replies kept with
json_ok=False), via benchmark.common.chat and benchmark.common.parse_label, imported unmodified.

    python distill/teacher/rewrite_labels.py --rows train_pool.jsonl --frames-root <frames> \
        --out labels_cleaned.jsonl --base-url http://127.0.0.1:8000/v1 --model teacher \
        --teacher qwen36 [--order-start 0 --order-end 24000]

Output rows: segment_id, order (if present on the input row), label, raw, json_ok, failed,
prompt_version, teacher, arm ("cleaned"). Reruns skip segment_ids already in --out.

distill-v3, --hosted: the teacher is a hosted model on Vertex AI's OpenAI-compatible endpoint
(`--model google/gemini-4-neon --hosted --effort medium`). Same prompt and frames; the request sends
no temperature and no thinking switch (the provider's defaults, as in the teacher selection), and
`reasoning_effort`. The access token comes from the VM's service account (metadata server), or from
`gcloud auth print-access-token` elsewhere; it is never printed or written. Each segment is asked
once: only failed requests (HTTP 429/5xx, network) are retried; any reply, even unusable, is kept.
Every reply's cost (input and output tokens, thinking included, at --price-in / --price-out per 1M)
goes to <out>.costs.jsonl; no new request starts once that ledger reaches --spend-cap (USD).
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import append_jsonl, chat, parse_label, read_jsonl  # noqa: E402

from prompts import FRAMES_N, MAX_TOKENS, PROMPT_VERSION, build_messages  # noqa: E402


def load_frames(frames_root: Path, segment_id: str, n: int = FRAMES_N) -> list[bytes] | None:
    seg_dir = frames_root / segment_id
    frames = []
    for i in range(n):
        p = seg_dir / f"{i}.jpg"
        if not p.exists():
            return None
        frames.append(p.read_bytes())
    return frames


VERTEX_URL = "https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi"


class Token:
    """Short-lived OAuth token, refreshed every 40 minutes; never printed."""

    def __init__(self) -> None:
        self._value, self._at, self._lock = "", 0.0, threading.Lock()

    def get(self) -> str:
        with self._lock:
            if not self._value or time.time() - self._at > 600:
                self._value, self._at = self._fetch(), time.time()
            return self._value

    def expire(self, stale: str) -> None:
        """Drop the token after an HTTP 401, unless another thread already replaced it."""
        with self._lock:
            if self._value == stale:
                self._value = ""

    @staticmethod
    def _fetch() -> str:
        import requests

        try:
            r = requests.get("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token",
                             headers={"Metadata-Flavor": "Google"}, timeout=5)
            r.raise_for_status()
            return r.json()["access_token"]
        except Exception:
            import shutil

            out = subprocess.run([shutil.which("gcloud") or "gcloud", "auth", "print-access-token"], capture_output=True, text=True, check=True)
            return out.stdout.strip()


def usage_cost(usage: dict[str, Any], price_in: float, price_out: float) -> tuple[int, int, float]:
    """(input tokens, output tokens incl. thinking, USD). Vertex reports thinking separately in
    completion_tokens_details.reasoning_tokens."""
    tin = int(usage.get("prompt_tokens") or 0)
    tout = int(usage.get("completion_tokens") or 0) + int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
    return tin, tout, tin * price_in / 1e6 + tout * price_out / 1e6


def hosted_call(args: argparse.Namespace, token: Token, messages: list[dict[str, Any]]) -> dict[str, Any]:
    """One request; retried only on HTTP 401 (new token), 429/5xx and network errors (no reply was produced)."""
    import requests

    payload = {"model": args.model, "messages": messages, "max_tokens": args.max_tokens,
               "reasoning_effort": args.effort}
    url = args.base_url.rstrip("/") + "/chat/completions"
    last = ""
    for attempt in range(1, args.retries + 1):
        try:
            tok = token.get()
            r = requests.post(url, json=payload, timeout=args.timeout,
                              headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json"})
            if r.status_code == 401:
                token.expire(tok)  # expired token: fetch a new one and ask again (no reply was produced)
                raise RuntimeError("HTTP 401")
            if r.status_code == 429 or r.status_code >= 500:
                raise RuntimeError(f"HTTP {r.status_code}")
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"[:300]
            if attempt < args.retries:
                time.sleep(min(5 * 2 ** (attempt - 1), 120))
    raise RuntimeError(last)


def label_one_hosted(row: dict[str, Any], frames_root: Path, args: argparse.Namespace, token: Token) -> tuple[dict[str, Any], dict[str, Any] | None]:
    out: dict[str, Any] = {"segment_id": row["segment_id"]}
    if "order" in row:
        out["order"] = row["order"]
    meta = {"prompt_version": PROMPT_VERSION, "teacher": args.teacher, "arm": "cleaned", "effort": args.effort}
    frames = load_frames(frames_root, row["segment_id"])
    if frames is None:
        return {**out, "label": "", "json_ok": False, "failed": True, "raw": "no cached frames", **meta}, None
    t0 = time.time()
    try:
        data = hosted_call(args, token, build_messages(row["task"], row.get("label", ""), frames))
    except RuntimeError as exc:
        return {**out, "label": "", "json_ok": False, "failed": True, "request_failed": True, "raw": str(exc), **meta}, None
    choice = data["choices"][0]
    text = (choice.get("message") or {}).get("content") or ""
    tin, tout, usd = usage_cost(data.get("usage") or {}, args.price_in, args.price_out)
    label, json_ok = parse_label(text)
    cut = choice.get("finish_reason") == "length"
    row_out = {**out, "label": "" if cut else label, "json_ok": json_ok and not cut, "failed": cut or not label,
               "raw": text[:500], "finish_reason": choice.get("finish_reason"), "tokens_in": tin, "tokens_out": tout,
               "cost_usd": round(usd, 6), "seconds": round(time.time() - t0, 1), "response_model": data.get("model"), **meta}
    return row_out, {"segment_id": row["segment_id"], "cost_usd": round(usd, 6), "t": round(time.time(), 1)}


def run_hosted(todo: list[dict[str, Any]], args: argparse.Namespace) -> int:
    """At most --workers requests in flight; none starts once the ledger reaches --spend-cap."""
    from concurrent.futures import FIRST_COMPLETED, wait

    ledger = Path(str(args.out) + ".costs.jsonl")
    spent = sum(r["cost_usd"] for r in read_jsonl(ledger)) if ledger.exists() else 0.0
    print(f"REWRITE|hosted model={args.model} effort={args.effort} spent_so_far=${spent:.2f} cap=${args.spend_cap:.2f}", flush=True)
    token = Token()
    token.get()
    failed = done = 0
    it = iter(todo)
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        running = set()
        while True:
            while len(running) < args.workers and spent < args.spend_cap:
                row = next(it, None)
                if row is None:
                    break
                running.add(ex.submit(label_one_hosted, row, args.frames_root, args, token))
            if not running:
                break
            finished, running = wait(running, return_when=FIRST_COMPLETED)
            for fut in finished:
                row_out, cost = fut.result()
                if row_out.get("request_failed"):
                    failed += 1          # no reply: not written, so a rerun asks again
                    print(f"REWRITE|request failed {row_out['segment_id']}: {row_out['raw']}", flush=True)
                    continue
                append_jsonl(args.out, row_out)
                if cost:
                    append_jsonl(ledger, cost)
                    spent += cost["cost_usd"]
                done += 1
                if done % 100 == 0:
                    print(f"REWRITE|{done}/{len(todo)} spent=${spent:.2f} request_failures={failed}", flush=True)
    stopped = spent >= args.spend_cap and done < len(todo)
    print(f"REWRITE|hosted done={done}/{len(todo)} spent=${spent:.2f} request_failures={failed}"
          f"{' STOPPED AT SPEND CAP' if stopped else ''}", flush=True)
    return 2 if stopped else 0


def label_one(row: dict[str, Any], frames_root: Path, args: argparse.Namespace) -> dict[str, Any]:
    out: dict[str, Any] = {"segment_id": row["segment_id"]}
    if "order" in row:
        out["order"] = row["order"]
    meta = {"prompt_version": PROMPT_VERSION, "teacher": args.teacher, "arm": "cleaned"}
    frames = load_frames(frames_root, row["segment_id"])
    if frames is None:
        return {**out, "label": "", "json_ok": False, "failed": True, "raw": "no cached frames", **meta}
    messages = build_messages(row["task"], row.get("label", ""), frames)
    try:
        reply = chat(args.base_url, args.model, messages, api_key=args.api_key, max_tokens=MAX_TOKENS,
                     timeout=args.timeout, retries=args.retries)
    except RuntimeError as exc:
        return {**out, "label": "", "json_ok": False, "failed": True, "raw": str(exc), **meta}
    label, json_ok = parse_label(reply["text"])
    return {**out, "label": label, "json_ok": json_ok, "failed": not label, "raw": reply["text"][:500], **meta}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=Path, nargs="+", required=True, help="one or more JSONL files of rows to label")
    ap.add_argument("--frames-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--teacher", required=True, help="identifier recorded on each output row")
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--order-start", type=int, default=None, help="keep rows with order in [start, end)")
    ap.add_argument("--order-end", type=int, default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--hosted", action="store_true", help="distill-v3: hosted teacher on Vertex AI")
    ap.add_argument("--project", default="YOUR_GCP_PROJECT", help="--hosted: GCP project for the Vertex endpoint")
    ap.add_argument("--effort", default="medium", help="--hosted: reasoning_effort")
    ap.add_argument("--max-tokens", type=int, default=32768, help="--hosted: output cap, thinking included")
    ap.add_argument("--price-in", type=float, default=3.0, help="--hosted: USD per 1M input tokens")
    ap.add_argument("--price-out", type=float, default=15.0, help="--hosted: USD per 1M output tokens (thinking included)")
    ap.add_argument("--spend-cap", type=float, default=0.0, help="--hosted: USD for this output file over all reruns; required")
    args = ap.parse_args()
    if args.hosted:
        if args.spend_cap <= 0:
            ap.error("--hosted needs --spend-cap")
        if args.base_url == "http://127.0.0.1:8000/v1":
            args.base_url = VERTEX_URL.format(project=args.project)
        if args.retries == 3:
            args.retries = 8
        if args.timeout == 300:
            args.timeout = 900
    if (args.order_start is None) != (args.order_end is None):
        ap.error("--order-start and --order-end must be given together")

    rows: list[dict[str, Any]] = []
    for p in args.rows:
        rows.extend(read_jsonl(p))
    if args.order_start is not None:
        rows = [r for r in rows if args.order_start <= r["order"] < args.order_end]
    if args.limit:
        rows = rows[: args.limit]
    done = {r["segment_id"] for r in read_jsonl(args.out)}
    todo = [r for r in rows if r["segment_id"] not in done]
    print(f"REWRITE|rows={len(rows)} done={len(done)} todo={len(todo)} model={args.model}", flush=True)
    if args.hosted:
        return run_hosted(todo, args)

    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(label_one, r, args.frames_root, args) for r in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            append_jsonl(args.out, row)
            failed += row["failed"]
            if i % 200 == 0 or i == len(todo):
                print(f"REWRITE|{i}/{len(todo)} failed={failed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
