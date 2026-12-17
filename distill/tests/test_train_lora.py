"""Tests for distill/sft/train_lora.py's pure row-building glue (no GPU, no model, no network)."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))

from train_lora import build_rows  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _train(tmp_path: Path) -> Path:
    train = tmp_path / "train.jsonl"
    _write_jsonl(train, [
        {"segment_id": "s0", "order": 0, "task": "t0", "source": "hdepic", "label": "orig0"},
        {"segment_id": "s1", "order": 1, "task": "t1", "source": "hdepic", "label": "orig1"},
        {"segment_id": "s2", "order": 4000, "task": "t2", "source": "hdepic", "label": "orig2"},  # out of window
    ])
    return train


def _cleaned(tmp_path: Path) -> Path:
    labels = tmp_path / "labels_cleaned.jsonl"
    _write_jsonl(labels, [
        {"segment_id": "s0", "label": "c0", "json_ok": True, "failed": False},
        {"segment_id": "s1", "label": "", "json_ok": False, "failed": True},  # failed rewrite
    ])
    return labels


def test_human_arm_uses_original_labels_on_the_same_segments_as_cleaned(tmp_path: Path):
    args = Namespace(train=_train(tmp_path), labels_cleaned=_cleaned(tmp_path),
                     order_start=0, order_end=4000, arm="human")
    rows, dropped = build_rows(args)
    assert dropped == ["s1"]  # failed in cleaned -> dropped from both arms
    assert [r["segment_id"] for r in rows] == ["s0"]
    assert rows[0]["label"] == "orig0"


def test_cleaned_arm_uses_the_cleaned_label(tmp_path: Path):
    args = Namespace(train=_train(tmp_path), labels_cleaned=_cleaned(tmp_path),
                     order_start=0, order_end=4000, arm="cleaned")
    rows, _ = build_rows(args)
    assert [r["label"] for r in rows] == ["c0"]


def test_cleaned_arm_needs_its_label_file(tmp_path: Path):
    args = Namespace(train=_train(tmp_path), labels_cleaned=None, order_start=0, order_end=4000, arm="cleaned")
    with pytest.raises(SystemExit):
        build_rows(args)
