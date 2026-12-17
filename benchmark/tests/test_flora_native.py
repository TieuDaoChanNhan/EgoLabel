"""flora_native helpers; NVIDIA's batch_utils is not needed for these."""

from benchmark.flora_native import episodes_from, episodes_todo, first_line, gold_targets, profile_for


def seg(ep, i, start, end, subset="fineart"):
    return {"segment_id": f"{ep}/{i:03d}", "episode_id": ep, "subset": subset, "start_sec": start, "end_sec": end}


def test_profile_human_only_for_homer():
    assert profile_for("homer") == "Human"
    for subset in ("fineart", "galaxea", "robointer_droid"):
        assert profile_for(subset) == "Robot actions"


def test_episodes_sorted_by_time():
    eps = episodes_from([seg("a", 1, 5.0, 9.0), seg("a", 0, 0.0, 5.0), seg("b", 0, 0.0, 3.0)])
    assert [s["segment_id"] for s in eps["a"]] == ["a/000", "a/001"]
    assert set(eps) == {"a", "b"}


def test_half_written_episode_is_redone():
    eps = episodes_from([seg("a", 0, 0, 1), seg("a", 1, 1, 2), seg("b", 0, 0, 1)])
    assert episodes_todo(eps, []) == ["a", "b"]
    assert episodes_todo(eps, [{"segment_id": "a/000"}]) == ["a", "b"]
    assert episodes_todo(eps, [{"segment_id": "a/000"}, {"segment_id": "a/001"}]) == ["b"]


def test_first_line_and_empty():
    assert first_line("  Pick up the cup.\nextra") == "Pick up the cup."
    assert first_line("") == ""
    assert first_line(None) == ""


def test_gold_targets_clamped_to_video():
    t = gold_targets([seg("a", 0, -0.1, 2.0), seg("a", 1, 2.0, 9.5)], duration_s=9.0)
    assert t == [{"start_s": 0.0, "end_s": 2.0}, {"start_s": 2.0, "end_s": 9.0}]
