"""Tests for distill/sft/score_by_bucket.py (no network, no GPU)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sft"))

from score_by_bucket import accuracies_by_bucket  # noqa: E402


def test_groups_by_length_bucket_not_subset():
    segments = [
        {"segment_id": "a", "length_bucket": "<1s"},
        {"segment_id": "b", "length_bucket": "<1s"},
        {"segment_id": "c", "length_bucket": ">15s"},
    ]
    verdicts = {"a": True, "b": False, "c": True}
    result = accuracies_by_bucket(segments, verdicts)
    assert result["<1s"] == {"match": 1, "n": 2, "acc": 0.5}
    assert result[">15s"] == {"match": 1, "n": 1, "acc": 1.0}


def test_missing_verdict_counts_as_no_match():
    segments = [{"segment_id": "a", "length_bucket": "1-5s"}]
    assert accuracies_by_bucket(segments, {})["1-5s"]["acc"] == 0.0
