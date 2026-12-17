"""Tests for build_splits.py's repeat-cap, root-based split, interleaving, and leak-check logic
(no network, no real data)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))

from build_splits import (  # noqa: E402
    apply_repeat_cap,
    choose_val_roots,
    interleave,
    leak_checks,
    needed_episodes,
    normalize_label,
    prefix_checks,
    split_robointer,
    subsample_to,
)


def _row(root, label, idx):
    return {"segment_id": f"robointer/{root}/{idx}", "source": "robointer", "group_id": root,
            "label": label, "task": "do x", "duration": 2.0}


def test_normalize_label_strips_and_lowercases():
    assert normalize_label("  Pick Up The Cup  ") == "pick up the cup"


def test_choose_val_roots_never_splits_a_root_and_hits_target_roughly():
    rows = []
    for i in range(50):
        root = f"root{i}"
        for j in range(3):  # 3 segments per root
            rows.append(_row(root, f"label{i}_{j}", j))
    val_roots = choose_val_roots(rows, target_segments=30, seed=0)
    val_segment_count = sum(1 for r in rows if r["group_id"] in val_roots)
    assert val_segment_count >= 30
    assert val_segment_count < 30 + 3  # never overshoots by more than one root's worth


def test_choose_val_roots_is_deterministic():
    rows = [_row(f"root{i}", "l", 0) for i in range(20)]
    a = choose_val_roots(rows, 5, seed=0)
    b = choose_val_roots(rows, 5, seed=0)
    assert a == b


def test_apply_repeat_cap_limits_exact_label_matches():
    rows = [_row(f"root{i}", "pick up the cup", i) for i in range(20)]
    rows += [_row(f"root{20 + i}", "unique label", i) for i in range(5)]
    capped = apply_repeat_cap(rows, max_per_label=10, seed=0)
    n_cup = sum(1 for r in capped if normalize_label(r["label"]) == "pick up the cup")
    assert n_cup == 10
    assert len(capped) == 15


def test_apply_repeat_cap_is_case_and_whitespace_insensitive():
    rows = [_row("r1", "Pick up the Cup", 0), _row("r2", " pick up the cup ", 1),
            _row("r3", "PICK UP THE CUP", 2)]
    capped = apply_repeat_cap(rows, max_per_label=2, seed=0)
    assert len(capped) == 2  # all 3 collapse to one normalized label, capped at 2


def test_subsample_to_returns_exact_n_or_all():
    rows = [_row(f"r{i}", "l", i) for i in range(5)]
    assert len(subsample_to(rows, 3, seed=0)) == 3
    assert len(subsample_to(rows, 10, seed=0)) == 5  # can't exceed available


def test_split_robointer_no_root_in_both_splits():
    rows = []
    for i in range(60):
        root = f"root{i}"
        for j in range(3):
            rows.append(_row(root, f"l{i}_{j}", j))
    train, val, info = split_robointer(rows, n_train=100, n_val=30, max_per_label=10, seed=0)
    train_roots = {r["group_id"] for r in train}
    val_roots = {r["group_id"] for r in val}
    assert train_roots.isdisjoint(val_roots)
    assert all(r["split"] == "train" for r in train)
    assert all(r["split"] == "val" for r in val)


def test_interleave_alternates_sources_and_assigns_order():
    h = [{"source": "hdepic", "id": i} for i in range(4)]
    r = [{"source": "robointer", "id": i} for i in range(4)]
    out = interleave(h, r, seed=0)
    assert len(out) == 8
    assert [row["source"] for row in out] == ["hdepic", "robointer"] * 4
    assert [row["order"] for row in out] == list(range(8))


def test_interleave_handles_unequal_lengths():
    h = [{"source": "hdepic", "id": i} for i in range(2)]
    r = [{"source": "robointer", "id": i} for i in range(5)]
    out = interleave(h, r, seed=0)
    assert len(out) == 7  # 2 hdepic + 5 robointer, interleaved as far as possible
    assert sum(1 for row in out if row["source"] == "hdepic") == 2
    assert sum(1 for row in out if row["source"] == "robointer") == 5


def test_prefix_checks_reports_robot_fraction_and_label_diversity():
    train = ([{"source": "robointer", "label": "pick", "duration": 2.0, "group_id": "r1"}] * 2
             + [{"source": "hdepic", "label": "open", "duration": 0.6, "group_id": "P01"}] * 2)
    out = prefix_checks(train, [4])
    assert out["4"]["robot_frac"] == 0.5
    assert out["4"]["hdepic_short_frac"] == 1.0
    assert out["4"]["n_hdepic_participants"] == 1
    assert out["4"]["n_distinct_labels"] == 2


def test_leak_checks_detect_overlap():
    hdepic_train = [{"group_id": "P01"}]
    hdepic_val = [{"group_id": "P01"}]  # leak: same participant in train and val
    hdepic_test = [{"group_id": "P03"}]
    robointer_train = [{"group_id": "root1"}]
    robointer_val = [{"group_id": "root2"}]
    result = leak_checks(hdepic_train, hdepic_val, hdepic_test, robointer_train, robointer_val, exclude_roots=set())
    assert result["hdepic_participant_overlap_train_val"] == ["P01"]
    assert result["robointer_root_overlap_train_val"] == []


def test_leak_checks_detect_excluded_root_present():
    result = leak_checks([], [], [], [{"group_id": "BAD"}], [], exclude_roots={"BAD"})
    assert result["robointer_excluded_roots_present_train"] == ["BAD"]


def test_needed_episodes_dedupes_chunk_episode_pairs():
    rows = [
        {"src": {"chunk": 0, "episode_index": 119}},
        {"src": {"chunk": 0, "episode_index": 119}},  # duplicate (same episode, another substask)
        {"src": {"chunk": 0, "episode_index": 400}},
        {"src": {"chunk": 8, "episode_index": 7}},
    ]
    result = needed_episodes(rows)
    assert result == [
        {"chunk": 0, "episode_index": 119},
        {"chunk": 0, "episode_index": 400},
        {"chunk": 8, "episode_index": 7},
    ]
