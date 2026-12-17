"""Training example construction for the SFT pilot: the exact same prompt as zero-shot scoring
(`benchmark.label.PROMPTS["egoant_raw"]`, imported unmodified) and Step 0's 5-frame cache, with
one target per segment: `{"label": "<arm's label>"}`. Images are passed to the HF processor as
PIL Images (content type "image"), not as base64 data URLs -- vLLM and `transformers` both
accept a chat-template image content block, just with a different payload shape.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.label import PROMPTS  # noqa: E402

ARM_PROMPT = "egoant_raw"


def load_frames(frames_root: Path, segment_id: str, n: int = 5) -> list[Any]:
    """The segment's n cached JPEG frames (Step 0's extraction) as PIL Images, in order.
    Checks all n files exist before opening any (and before importing PIL), so an incomplete
    cache is reported with an empty list rather than a partial read."""
    seg_dir = frames_root / segment_id
    paths = [seg_dir / f"{i}.jpg" for i in range(n)]
    if not all(p.exists() for p in paths):
        return []
    from PIL import Image

    return [Image.open(p).convert("RGB") for p in paths]


def target_text(label: str) -> str:
    import json

    return json.dumps({"label": label})


def build_train_messages(task: str, frames: list[Any], label: str) -> list[dict[str, Any]]:
    """system + user (task + frames) + assistant (target JSON), for `apply_chat_template`."""
    p = PROMPTS[ARM_PROMPT]
    user_content: list[dict[str, Any]] = [{"type": "text", "text": p["user"].format(task=task)}]
    for img in frames:
        user_content.append({"type": "image", "image": img})
    return [
        {"role": "system", "content": p["system"]},
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": [{"type": "text", "text": target_text(label)}]},
    ]


def build_eval_messages(task: str, frames: list[Any]) -> list[dict[str, Any]]:
    """Same as build_train_messages but without the assistant turn, for the token-match check."""
    p = PROMPTS[ARM_PROMPT]
    user_content: list[dict[str, Any]] = [{"type": "text", "text": p["user"].format(task=task)}]
    for img in frames:
        user_content.append({"type": "image", "image": img})
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": user_content}]


def answer_start(input_ids, im_start_id: int, skip: list[int] | None = None) -> int:
    """Index of the first answer token: right after the last '<|im_start|>assistant\\n', and after `skip`
    when it follows (the empty thinking block of Qwen3.5 templates, which also ends the generation prompt,
    so it is prompt, not answer)."""
    ids = input_ids.tolist()
    last = len(ids) - 1 - ids[::-1].index(im_start_id)
    a0 = last + 3  # <|im_start|>, 'assistant', '\n'
    if skip and ids[a0:a0 + len(skip)] == skip:
        a0 += len(skip)
    return a0
