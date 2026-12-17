"""Teacher prompt for the `cleaned` labels: the teacher sees the segment's 5 frames, the episode
task and the original label, and rewrites the label into one fixed convention (the system prompt).
The `human` arm uses the original label as it is and needs no prompt.

Frames: the same 5-frame JPEG cache used for training (`distill/data/extract_frames.py`, n=5,
longest side <= 640 px, JPEG quality 85).

Decoding (enforced by the caller via `benchmark.common.chat`): temperature 0, thinking disabled,
max_tokens=64. Replies are parsed with `benchmark.common.parse_label`; a reply that is not valid
JSON is kept with `json_ok=False` and never retried for that reason.

The prompt text is frozen: the training labels were written with it (`teacher-v1`). A change needs
a new PROMPT_VERSION and new labels.
"""

from __future__ import annotations

import base64
from typing import Any

PROMPT_VERSION = "teacher-v1"

FRAMES_N = 5
MAX_SIDE = 640
QUALITY = 85
MAX_TOKENS = 64

SYSTEM_PROMPT = (
    "You write a short imperative English instruction describing the manipulation event "
    "completed in a video segment. State the main action, the main object, and the pick-up or "
    "put-down location when visible. Do not describe the actor or which hand performs the "
    "action. Do not state the purpose of the action. "
    'Reply with ONLY JSON: {"label": "..."}.'
)

USER_PROMPT = (
    "I will send frames sampled evenly across one video segment, in order.\n"
    "Episode task (context only): {task}\n"
    "Original annotation: {orig_label}\n"
    "Rewrite the original annotation into a label that follows the convention, using the frames "
    "to check and correct it."
)


def build_messages(task: str, orig_label: str, frames: list[bytes]) -> list[dict[str, Any]]:
    """Chat messages asking the teacher to rewrite one original label."""
    content: list[dict[str, Any]] = [{"type": "text", "text": USER_PROMPT.format(task=task, orig_label=orig_label)}]
    content += [
        {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode("ascii")}}
        for b in frames
    ]
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": content}]
