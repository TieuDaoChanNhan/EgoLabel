"""Tests for distill/sft/data.py (no network, no GPU, no real model)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))

from data import answer_start, build_eval_messages, build_train_messages, load_frames, target_text  # noqa: E402


class _FakeTensor1D:
    """Stand-in for a 1D torch.Tensor: only the `.tolist()` method answer_start() uses."""

    def __init__(self, values: list[int]):
        self._values = values

    def tolist(self) -> list[int]:
        return self._values


def test_target_text_is_the_label_json_contract():
    assert target_text("pick up the cup") == '{"label": "pick up the cup"}'


def test_build_train_messages_has_three_turns_with_images_in_user_and_target_in_assistant():
    frames = ["frame0", "frame1", "frame2", "frame3", "frame4"]
    messages = build_train_messages("pour the oil", frames, "pour oil into the pan")
    assert [m["role"] for m in messages] == ["system", "user", "assistant"]
    images = [c for c in messages[1]["content"] if c["type"] == "image"]
    assert [c["image"] for c in images] == frames
    assert messages[2]["content"][0]["text"] == target_text("pour oil into the pan")
    assert "pour the oil" in messages[1]["content"][0]["text"]


def test_build_eval_messages_has_no_assistant_turn():
    messages = build_eval_messages("pour the oil", ["f0"])
    assert [m["role"] for m in messages] == ["system", "user"]


def test_load_frames_returns_empty_list_when_incomplete(tmp_path: Path):
    seg_dir = tmp_path / "seg1"
    seg_dir.mkdir()
    (seg_dir / "0.jpg").write_bytes(b"\xff\xd8\xff\xd9")  # minimal-ish, not even valid, but present
    assert load_frames(tmp_path, "seg1", n=5) == []


def test_answer_start_finds_the_last_assistant_turn():
    im_start_id = 99
    # <|im_start|> system ... <|im_start|> user ... <|im_start|> assistant \n <answer tokens>
    ids = [im_start_id, 1, 2, im_start_id, 3, 4, im_start_id, 5, 6, 7, 8, 9]
    idx = answer_start(_FakeTensor1D(ids), im_start_id)
    # last im_start_id is at index 6; answer starts 3 tokens later (im_start, 'assistant', '\n')
    assert idx == 9
    assert ids[idx:] == [7, 8, 9]
