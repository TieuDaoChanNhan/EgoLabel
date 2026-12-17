"""Learning-rate schedule (linear warmup, then constant -- no decay) and checkpoint-step
bookkeeping for SFT runs.

Step 2's pilot used `warmup_frac=0.03` of its 250 total steps, i.e. `round(0.03*250)` = 8
warmup steps (see `test_sft_schedule.py`). Step 3 fixes that same 8-step warmup for every run
regardless of `total_steps` (pass `warmup_steps=8` explicitly) -- a fraction of a *longer* run
(e.g. 3% of 2500 steps = 75) would push checkpoint 1k (step 62) still inside warmup and
artificially depress the start of the learning curve, which is exactly what Step 3 is trying
to measure cleanly."""

from __future__ import annotations


def warmup_then_constant_lr(step: int, total_steps: int, lr: float, warmup_frac: float = 0.03,
                             warmup_steps: int | None = None) -> float:
    """`step` is 0-indexed. Linear ramp to `lr` over the warmup steps, then held constant.
    If `warmup_steps` is given it is used as-is (fixed-step warmup); otherwise it is derived
    from `warmup_frac * total_steps` (Step 2's original behavior)."""
    if warmup_steps is None:
        warmup_steps = max(1, round(warmup_frac * total_steps))
    if step < warmup_steps:
        return lr * (step + 1) / warmup_steps
    return lr


def checkpoint_steps(checkpoint_samples: list[int], effective_batch: int) -> list[int]:
    """Optimizer step (1-indexed) at which each sample count has just been processed, e.g.
    [1000, 2000, 4000] samples at effective_batch=16 -> steps [62, 125, 250]."""
    return sorted({n // effective_batch for n in checkpoint_samples})
