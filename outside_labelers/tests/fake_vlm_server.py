"""OpenAI-compatible stand-in VLM for the oracle test (tests/run_oracle.sh).

tests/oracle_annotate.py adds a marker to every segment prompt naming the episode and the time
window it covers: [[ORACLE {"episode_id", "w0", "w1", "images"}]]. The answer is the gold segments of
that episode inside that window, in window-relative seconds, so a correct pipeline and read-back
must give the gold labels back. Each request is logged (prompt kind, marker, images received).

    python tests/fake_vlm_server.py --port 18001 --gold segments.jsonl --log requests.jsonl
"""

from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MARK = re.compile(r"\[\[ORACLE (\{.*?\})\]\]")
GOLD: dict[str, list[dict]] = {}
LOG = ""


def text_and_images(messages: list[dict]) -> tuple[str, int]:
    texts, images = [], 0
    for m in messages:
        content = m.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content or []
        for part in parts:
            if part.get("type") == "text":
                texts.append(part["text"])
            elif part.get("type") == "image_url":
                images += 1
    return "\n".join(texts), images


def reply_for(text: str) -> tuple[str, str]:
    """(prompt kind, answer) for lerobot-annotate's describe and segment prompts."""
    if '"description"' in text and "OBSERVATION" in text:
        return "describe", json.dumps({"description": "0.0-2.0s: the hand reaches for the cup; 2.0-4.0s: it lifts the cup."})
    mark = MARK.search(text)
    if '"subtasks"' in text and mark:
        o = json.loads(mark.group(1))
        spans = []
        for g in GOLD[o["episode_id"]]:
            a, b = max(g["start_sec"], o["w0"]), min(g["end_sec"], o["w1"])
            if b - a > 1e-3:
                spans.append({"text": g["label"], "start": round(a - o["w0"], 3), "end": round(b - o["w0"], 3)})
        return "segment", json.dumps({"subtasks": spans})
    return "other", json.dumps({})


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, obj: dict, code: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/").endswith("/models"):
            self._send({"object": "list", "data": [{"id": "oracle", "object": "model"}]})
        else:
            self._send({"error": "not found"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
        text, images = text_and_images(req.get("messages", []))
        kind, content = reply_for(text)
        mark = MARK.search(text)
        with open(LOG, "a") as f:
            f.write(json.dumps({"kind": kind, "oracle": json.loads(mark.group(1)) if mark else None, "images": images}) + "\n")
        self._send({"id": "oracle", "object": "chat.completion", "created": int(time.time()), "model": req.get("model"),
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=18001)
    ap.add_argument("--gold", required=True, help="WGO segments.jsonl")
    ap.add_argument("--log", required=True)
    a = ap.parse_args()
    LOG = a.log
    with open(a.gold) as f:
        for line in f:
            if line.strip():
                g = json.loads(line)
                GOLD.setdefault(g["episode_id"], []).append(g)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()
