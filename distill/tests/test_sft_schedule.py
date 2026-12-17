"""Tests for distill/sft/schedule.py (no network, no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))

from schedule import checkpoint_steps, warmup_then_constant_lr  # noqa: E402


def test_lr_ramps_linearly_during_warmup():
    total_steps, lr = 250, 1e-4
    first = warmup_then_constant_lr(0, total_steps, lr)
    last_warmup = warmup_then_constant_lr(7, total_steps, lr)  # warmup_steps = round(0.03*250) = 8
    assert first < last_warmup
    assert last_warmup <= lr


def test_lr_is_exactly_constant_after_warmup():
    total_steps, lr = 250, 1e-4
    after = [warmup_then_constant_lr(s, total_steps, lr) for s in (8, 50, 100, 249)]
    assert all(v == lr for v in after)


def test_lr_never_exceeds_target():
    total_steps, lr = 250, 1e-4
    for s in range(total_steps):
        assert warmup_then_constant_lr(s, total_steps, lr) <= lr + 1e-12


def test_checkpoint_steps_matches_the_spec_example():
    assert checkpoint_steps([1000, 2000, 4000], effective_batch=16) == [62, 125, 250]


def test_checkpoint_steps_matches_the_full_40k_spec_example():
    assert checkpoint_steps([1000, 2000, 4000, 8000, 16000, 32000, 40000], effective_batch=16) \
        == [62, 125, 250, 500, 1000, 2000, 2500]


def test_fixed_warmup_steps_overrides_warmup_frac():
    # Step 3: same 8-step warmup regardless of total_steps (a 2500-step run must NOT warm up
    # for 75 steps, which is what 3% of 2500 would give).
    lr = 1e-4
    assert warmup_then_constant_lr(0, 2500, lr, warmup_steps=8) == lr * 1 / 8
    assert warmup_then_constant_lr(7, 2500, lr, warmup_steps=8) == lr
    assert warmup_then_constant_lr(500, 2500, lr, warmup_steps=8) == lr


def test_fixed_warmup_steps_matches_pilots_fraction_based_value():
    # Step 2 pilot: round(0.03*250) = 8. Step 3's fixed warmup_steps=8 must reproduce it exactly.
    lr = 1e-4
    for s in range(250):
        assert warmup_then_constant_lr(s, 250, lr, warmup_steps=8) == warmup_then_constant_lr(s, 250, lr)
