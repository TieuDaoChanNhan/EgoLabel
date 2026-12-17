"""distill-v3 pure logic: split, task dropout, hosted-teacher cost, decisions (no GPU, no network)."""

from __future__ import annotations

import random
import sys
from argparse import Namespace
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "distill" / "data"))
sys.path.insert(0, str(ROOT / "distill" / "v3"))
sys.path.insert(0, str(ROOT / "distill" / "teacher"))
sys.path.insert(0, str(ROOT / "distill" / "sft"))

import decide  # noqa: E402
import split_v3  # noqa: E402
from rewrite_labels import usage_cost  # noqa: E402
from train_lora import apply_task_dropout, target_modules  # noqa: E402


def pool(n_eps: int = 60, per_ep: int = 10) -> list[dict]:
    rows, k = [], 0
    for src in ("a", "b", "c"):
        for e in range(n_eps):
            for i in range(per_ep):
                rows.append({"segment_id": f"{src}/{e}/{i}", "source": src, "episode_id": f"{src}{e}",
                             "task": "t", "label": "l", "order": k})
                k += 1
    random.Random(0).shuffle(rows)
    return rows


def test_split_is_disjoint_by_episode_and_sized():
    sft, grpo = split_v3.split(pool(), per_source=100, seed=3)
    rep = split_v3.report(sft, grpo)
    assert rep["episodes_in_both"] == 0 and rep["segments_in_both"] == 0
    assert len(sft) + len(grpo) == 1800
    for src, n in rep["grpo"]["by_source"].items():
        assert 100 <= n < 110
    assert [r["order"] for r in sft] == list(range(len(sft)))
    assert [r["pool_order"] for r in sft] == sorted(r["pool_order"] for r in sft)


def test_split_is_deterministic():
    a = split_v3.split(pool(), 100, 3)
    b = split_v3.split(pool(), 100, 3)
    assert [r["segment_id"] for r in a[1]] == [r["segment_id"] for r in b[1]]


def test_task_dropped_is_fixed_and_about_half():
    ids = [f"seg{i}" for i in range(4000)]
    flags = [split_v3.task_dropped(s) for s in ids]
    assert flags == [split_v3.task_dropped(s) for s in ids]
    assert 0.46 < sum(flags) / len(flags) < 0.54


def test_apply_task_dropout_only_changes_task():
    rows = [{"segment_id": "x", "task": "cook", "label": "L", "task_dropped": True},
            {"segment_id": "y", "task": "cook", "label": "M", "task_dropped": False}]
    out = apply_task_dropout(rows)
    assert out[0]["task"] == "not given" and out[0]["label"] == "L"
    assert out[1] == rows[1]


def test_vision_target_regex():
    import re

    lang = re.compile(target_modules(False))
    both = re.compile(target_modules(True))
    v = "model.visual.blocks.3.attn.qkv"
    m = "model.visual.merger.linear_fc1"
    l = "model.language_model.layers.0.self_attn.q_proj"
    assert not lang.fullmatch(v) and both.fullmatch(v) and both.fullmatch(m)
    assert lang.fullmatch(l) and both.fullmatch(l)
    assert not both.fullmatch("model.visual.patch_embed.proj")


def test_usage_cost_counts_reasoning():
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 100_000,
             "completion_tokens_details": {"reasoning_tokens": 900_000}}
    tin, tout, usd = usage_cost(usage, 3.0, 15.0)
    assert (tin, tout) == (1_000_000, 1_000_000) and usd == pytest.approx(18.0)


def _segments():
    segs = []
    for src in ("h", "r"):
        for e in range(20):
            for i in range(5):
                segs.append({"segment_id": f"{src}{e}_{i}", "subset": src, "episode_id": f"{src}{e}"})
    return segs


def _runs(segs, p_task, p_notask, seeds=(0, 1, 2)):
    out = {}
    for s in seeds:
        rng = random.Random(100 * s + int(p_task * 1000))
        out[s] = {"task": {x["segment_id"]: rng.random() < p_task for x in segs},
                  "notask": {x["segment_id"]: rng.random() < p_notask for x in segs}}
    return out


def test_threshold_is_two_pooled_sd():
    assert decide.threshold({"a": [0.1, 0.2, 0.3], "b": [0.5, 0.5, 0.5]}) == pytest.approx(2 * (0.005 ** 0.5))


def test_decide_clear_win_and_no_win():
    segs = _segments()
    data = {"A": _runs(segs, 0.9, 0.8), "B": _runs(segs, 0.3, 0.2), "C": _runs(segs, 0.31, 0.21)}
    res = decide.decide(segs, data, [("A", "B"), ("C", "B")], None, None, draws=300)
    assert res["comparisons"]["A vs B"]["beats"] is True
    assert res["comparisons"]["C vs B"]["beats"] is False
    assert set(res["arms"]["A"]) >= {"score", "task", "notask", "runs"}


def test_beats_needs_both_conditions():
    assert decide.beats(0.05, [0.01, 0.09], 0.02)
    assert not decide.beats(0.01, [0.001, 0.02], 0.02)
    assert not decide.beats(0.05, [-0.01, 0.1], 0.02)
