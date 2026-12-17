"""Tests for distill/teacher/prompts.py (no network, no GPU)."""

from __future__ import annotations

import base64
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "teacher"))

from prompts import FRAMES_N, PROMPT_VERSION, SYSTEM_PROMPT, build_messages  # noqa: E402


def test_prompt_version_is_v1():
    assert PROMPT_VERSION == "teacher-v1"


def test_system_prompt_forbids_actor_hand_and_purpose_and_demands_json():
    low = SYSTEM_PROMPT.lower()
    assert "actor" in low and "hand" in low
    assert "purpose" in low
    assert '{"label"' in SYSTEM_PROMPT


def test_messages_have_task_original_label_and_frames():
    frames = [b"\xff\xd8fake1", b"\xff\xd8fake2"]
    messages = build_messages("pour the oil", "walk to the stove", frames)
    assert messages[0] == {"role": "system", "content": SYSTEM_PROMPT}
    content = messages[1]["content"]
    assert "pour the oil" in content[0]["text"]
    assert "walk to the stove" in content[0]["text"]
    images = [c for c in content if c["type"] == "image_url"]
    assert len(images) == 2
    assert images[0]["image_url"]["url"] == "data:image/jpeg;base64," + base64.b64encode(frames[0]).decode("ascii")


def test_frames_n_matches_the_frame_cache():
    assert FRAMES_N == 5
