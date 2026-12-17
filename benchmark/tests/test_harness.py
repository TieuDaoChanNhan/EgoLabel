"""Unit tests for the WGO-Bench harness. No GPU, network or video needed."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from benchmark import common, compare, judge, judge_agreement, label, score, wgo_prepare


def test_parse_label_json_and_fallback():
    assert common.parse_label('{"label": "open the lid"}') == ("open the lid", True)
    assert common.parse_label('Sure. {"subtask": "place cup in sink"}') == ("place cup in sink", True)
    assert common.parse_label('"pour water into the glass"\nextra') == ("pour water into the glass", False)
    assert common.parse_label("") == ("", False)


def test_parse_match():
    assert common.parse_match('{"match": true}') is True
    assert common.parse_match('answer: {"match": false}') is False
    assert common.parse_match("TRUE") is True
    with pytest.raises(ValueError):
        common.parse_match("true or false")


def test_message_text_uses_reasoning_when_content_empty():
    assert common.message_text({"content": None, "reasoning_content": '{"match": true}'}) == '{"match": true}'


def test_sample_indices():
    assert label.sample_indices(100, 10, 50, 5) == [10, 20, 30, 40, 50]
    assert label.sample_indices(30, 25, 90, 3) == [25, 27, 29]
    assert label.sample_indices(30, 5, 5, 1) == [5]


def test_model_input_drops_gold_label():
    seg = {"segment_id": "homer_1/000", "video": "v.mp4", "start_sec": 0.0, "end_sec": 1.0,
           "task": "t", "label": "GOLD", "subset": "homer", "episode_id": "homer_1"}
    assert "label" not in label.model_input(seg)
    messages = label.build_messages("egoant_raw", "pour water", [b"\xff\xd8"])
    assert "GOLD" not in json.dumps(messages)
    assert "pour water" in messages[1]["content"][0]["text"]


def test_prepare_rows():
    assert wgo_prepare.subset_of("homer_12") == "homer"
    assert wgo_prepare.subset_of("droid_3") == "droid"
    segs = wgo_prepare.parse_segments('[{"start_sec": 0, "end_sec": 7.7, "subtask": "twist open the lid"}]')
    rows = wgo_prepare.segment_rows("homer_1", "pour water", segs, "videos/homer/homer_1.mp4")
    assert rows == [{"segment_id": "homer_1/000", "episode_id": "homer_1", "subset": "homer",
                     "video": "videos/homer/homer_1.mp4", "start_sec": 0.0, "end_sec": 7.7,
                     "task": "pour water", "label": "twist open the lid"}]


def test_judge_prompt_matches_rubric_slots():
    p = judge.judge_prompt(" gold ", "pred", "task")
    assert "Gold label:\ngold\n" in p and "Predicted label:\npred\n" in p and '{"match": true}' in p


def _segments():
    return [
        {"segment_id": "homer_1/000", "episode_id": "homer_1", "subset": "homer", "label": "a", "task": "t"},
        {"segment_id": "homer_1/001", "episode_id": "homer_1", "subset": "homer", "label": "b", "task": "t"},
        {"segment_id": "homer_2/000", "episode_id": "homer_2", "subset": "homer", "label": "c", "task": "t"},
        {"segment_id": "droid_1/000", "episode_id": "droid_1", "subset": "droid", "label": "d", "task": "t"},
    ]


def test_pairs_from_preds_marks_missing_and_failed():
    preds = [{"segment_id": "homer_1/000", "label": "x", "failed": False},
             {"segment_id": "homer_1/001", "label": "", "failed": True}]
    pairs = judge.pairs_from_preds(_segments(), preds)
    assert [p["pred_failed"] for p in pairs] == [False, True, True, True]


def test_failed_prediction_is_no_match_without_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("judge must not be called")

    monkeypatch.setattr(judge, "chat", boom)
    args = argparse.Namespace(model="m")
    row = judge.judge_pair({"id": "x", "gold_label": "a", "pred_label": "", "pred_failed": True}, {}, args)
    assert row["match"] is False


def test_judge_pair_uses_cache(tmp_path, monkeypatch):
    calls = []

    def fake_chat(base_url, model, messages, **kw):
        calls.append(messages)
        return {"text": '{"match": true}', "usage": {}}

    monkeypatch.setattr(judge, "chat", fake_chat)
    args = argparse.Namespace(model="m", base_url="u", api_key="k", max_tokens=64, timeout=1, retries=1,
                              thinking=False, cache=tmp_path / "cache.jsonl")
    cache: dict = {}
    pair = {"id": "x", "gold_label": "a", "pred_label": "b", "task": "t", "pred_failed": False}
    assert judge.judge_pair(pair, cache, args)["match"] is True
    assert judge.judge_pair(pair, cache, args)["cached"] is True
    assert len(calls) == 1
    assert len(common.read_jsonl(args.cache)) == 1


def test_accuracies_pooled_and_subset_average():
    verdicts = {"homer_1/000": True, "homer_1/001": False, "homer_2/000": True, "droid_1/000": True}
    a = score.accuracies(_segments(), verdicts)
    assert a["match"] == 3 and a["n"] == 4
    assert a["pooled"] == pytest.approx(0.75)
    assert a["per_subset"]["homer"]["acc"] == pytest.approx(2 / 3)
    assert a["subset_avg"] == pytest.approx((2 / 3 + 1.0) / 2)


def test_missing_verdict_counts_as_no_match():
    assert score.accuracies(_segments(), {})["pooled"] == 0.0


def test_bootstrap_is_deterministic_and_bounded():
    verdicts = {"homer_1/000": True, "homer_1/001": False, "homer_2/000": True, "droid_1/000": True}
    b1 = score.bootstrap(_segments(), verdicts, draws=200, seed=1)
    b2 = score.bootstrap(_segments(), verdicts, draws=200, seed=1)
    assert b1 == b2
    lo, hi = b1["pooled_ci95"]
    assert 0.0 <= lo <= hi <= 1.0


def test_agreement_and_kappa():
    r = judge_agreement.agreement([True, True, False, False], [True, False, False, False])
    assert r["agreement"] == 0.75
    assert r["table"] == {"ref_true_ours_true": 1, "ref_true_ours_false": 1,
                          "ref_false_ours_true": 0, "ref_false_ours_false": 2}
    assert r["kappa"] == 0.5
    assert judge_agreement.agreement([True, False], [True, False])["kappa"] == 1.0


def test_extract_pairs_fills_task():
    egoant = {"per_episode": [{"id": "homer_1", "pairs": [
        {"pred_i": 4, "gold_j": 6, "gold_label": "g", "pred_label": "p", "semantic_match": True, "judge_model": "gemini"},
        {"pred_i": 5, "gold_j": 7, "gold_label": "g2", "pred_label": "p2", "semantic_match": None},
    ]}]}
    rows = judge_agreement.extract_pairs(egoant, {"homer_1": "pour water"})
    assert len(rows) == 1
    assert rows[0]["id"] == "homer_1/p004-g006" and rows[0]["task"] == "pour water"
    assert rows[0]["reference_match"] is True


def test_compare_identical_labelers_is_not_clear():
    v = {"homer_1/000": True, "homer_1/001": False, "homer_2/000": True, "droid_1/000": True}
    r = compare.compare(_segments(), v, dict(v), draws=200)
    assert r["diff_pooled"] == 0 and r["only_a_right"] == 0 and r["only_b_right"] == 0
    assert r["bootstrap"]["pooled"]["clear"] is False


def test_compare_counts_and_direction():
    va = {s["segment_id"]: True for s in _segments()}
    vb = {"homer_1/000": True}
    r = compare.compare(_segments(), va, vb, draws=200)
    assert r["diff_pooled"] == pytest.approx(0.75)
    assert (r["only_a_right"], r["only_b_right"]) == (3, 0)
    lo, hi = r["bootstrap"]["pooled"]["ci95"]
    assert 0 < lo <= hi


def test_cached_frames_reads_exactly_n_or_nothing(tmp_path):
    from benchmark.label import cached_frames

    seg = tmp_path / "hdepic" / "P01-x" / "P01-x-1"
    seg.mkdir(parents=True)
    for i in range(5):
        (seg / f"{i}.jpg").write_bytes(bytes([i]))
    assert cached_frames(tmp_path, "hdepic/P01-x/P01-x-1", 5) == [bytes([i]) for i in range(5)]
    (seg / "4.jpg").unlink()
    assert cached_frames(tmp_path, "hdepic/P01-x/P01-x-1", 5) == []


def test_resume_keeps_good_rows_and_refuses_another_model():
    rows = [{"segment_id": "a", "failed": False, "model": "m", "prompt": "p"},
            {"segment_id": "b", "failed": True, "model": "m", "prompt": "p"}]
    assert [r["segment_id"] for r in label.resume_rows(rows, "m", "p")] == ["a"]
    with pytest.raises(SystemExit):
        label.resume_rows(rows, "other", "p")


def test_reasoning_without_answer_is_a_failed_label(monkeypatch):
    seg = {"segment_id": "s", "video": "v", "start_sec": 0, "end_sec": 1, "task": "t"}
    args = argparse.Namespace(frames=1, max_side=640, quality=85, prompt="egoant_raw", base_url="", model="m",
                              api_key="", timeout=1, retries=1)
    monkeypatch.setattr(label, "segment_frames", lambda *a: [b"x"])
    for text, expected in (("The user wants", ""), ('{"label": "open lid"}', "open lid")):
        monkeypatch.setattr(label, "chat", lambda *a, text=text, **k: {"text": text, "from_reasoning": True})
        row = label.label_one(seg, label.Path("."), args)
        assert (row["label"], row["failed"]) == (expected, not expected)


def test_frames_fall_back_to_pyav_when_opencv_decodes_nothing(monkeypatch):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")

    class NoFrames:
        def __init__(self, path): pass
        def isOpened(self): return True
        def get(self, prop): return 30
        def set(self, *a): pass
        def read(self): return False, None
        def release(self): pass

    monkeypatch.setattr(cv2, "VideoCapture", NoFrames)
    monkeypatch.setattr(label, "pyav_frames", lambda video, idx: [np.zeros((8, 8, 3), np.uint8) for _ in idx])
    assert len(label.segment_frames(label.Path("x.mp4"), 0, 1, 5, 640, 85)) == 5


def test_task_mode_none_hides_only_the_task():
    seg = {"segment_id": "s", "video": "v", "start_sec": 0, "end_sec": 1, "task": "stock candles", "label": "gold"}
    assert label.model_input(seg)["task"] == "stock candles"
    hidden = label.model_input(seg, "none")
    assert hidden["task"] == "not given" and "label" not in hidden
    assert {k: v for k, v in hidden.items() if k != "task"} == {k: v for k, v in label.model_input(seg).items() if k != "task"}
    text = label.build_messages("egoant_raw", hidden["task"], [b"x"])[1]["content"][0]["text"]
    assert "Episode task (context only): not given" in text and "stock candles" not in text
    with pytest.raises(ValueError):
        label.model_input(seg, "hidden")


def test_task_mode_reaches_the_prompt(monkeypatch):
    seg = {"segment_id": "s", "video": "v", "start_sec": 0, "end_sec": 1, "task": "stock candles"}
    seen = []
    monkeypatch.setattr(label, "segment_frames", lambda *a: [b"x"])
    monkeypatch.setattr(label, "chat", lambda url, model, messages, **k: seen.append(messages) or {"text": '{"label": "put candle"}'})
    for mode in ("given", "none"):
        args = argparse.Namespace(frames=1, max_side=640, quality=85, prompt="egoant_raw", base_url="", model="m",
                                  api_key="", timeout=1, retries=1, task_mode=mode)
        label.label_one(seg, label.Path("."), args)
    assert "stock candles" in seen[0][1]["content"][0]["text"]
    assert "not given" in seen[1][1]["content"][0]["text"]


def test_resume_refuses_another_task_mode():
    rows = [{"segment_id": "a", "failed": False, "model": "m", "prompt": "p"}]
    assert label.resume_rows(rows, "m", "p", "given") == rows
    with pytest.raises(SystemExit):
        label.resume_rows(rows, "m", "p", "none")


def test_fineart_segments_from_starts_are_contiguous():
    from benchmark import fineart_prepare as fp
    subs = fp.subtasks_of([
        {"role": "assistant", "content": "Put the cup on the shelf", "style": "subtask", "timestamp": 18.4},
        {"role": "assistant", "content": "Put the bowl on the shelf", "style": "subtask", "timestamp": 1.9},
        {"role": "assistant", "content": "summary of the demo", "style": "demonstration", "timestamp": 0.0},
        {"role": "assistant", "content": "", "style": "subtask", "timestamp": 30.0},
        {"role": "assistant", "content": "Close the box", "style": "subtask", "timestamp": 40.0},
    ])
    segs = fp.segments_from_starts(subs, 50.0)
    assert [(s["start_sec"], s["end_sec"], s["label"]) for s in segs] == [
        (1.9, 18.4, "Put the bowl on the shelf"), (18.4, 30.0, "Put the cup on the shelf"), (40.0, 50.0, "Close the box")]
    rows = fp.segment_rows(760, "Stock candles on shelf", segs, "videos/fineart/fineart_000760.mp4")
    assert rows[0]["segment_id"] == "fineart_000760/000" and rows[0]["subset"] == "fineart"
    assert rows[0]["task"] == "Stock candles on shelf" and set(rows[0]) == {
        "segment_id", "episode_id", "subset", "video", "start_sec", "end_sec", "task", "label"}


def test_fineart_selection_checks():
    from benchmark import fineart_prepare as fp
    task_of = {i: ("a" if i < 6 else "b") for i in range(8)}
    assert fp.check_selection(list(range(8)), task_of, [100], episodes=8, tasks=2) == {"a": 6, "b": 2}
    with pytest.raises(ValueError):
        fp.check_selection(list(range(8)), task_of, [3], episodes=8, tasks=2)
    with pytest.raises(ValueError):
        fp.check_selection(list(range(7)), task_of, [], episodes=8, tasks=2)
    with pytest.raises(ValueError):
        fp.check_selection([0, 0, 1, 2, 3, 4, 5, 6], task_of, [], episodes=8, tasks=2)
    with pytest.raises(ValueError):
        fp.check_selection(list(range(6)), task_of, [], episodes=6, tasks=2)


def test_fineart_episode_list_file():
    from benchmark import fineart_prepare as fp
    spec = fp.load_spec()
    idx = spec["episode_indices"]
    assert len(idx) == 100 == len(set(idx)) and not set(idx) & set(spec["excluded_episode_indices"])
    assert spec["camera"] == "observation.images.cam_high" and len(spec["revision"]) == 40


def test_task_bootstrap_resamples_whole_tasks():
    segs = [{"segment_id": f"{t}{e}{k}", "episode_id": f"{t}{e}", "subset": "fineart", "task": t}
            for t in "ab" for e in range(5) for k in range(2)]
    v = {s["segment_id"]: s["task"] == "a" for s in segs}
    lo, hi = score.bootstrap(segs, v, draws=300, by="task")["pooled_ci95"]
    assert lo == 0.0 and hi == 1.0  # a draw of two tasks is a, a / a, b / b, b
    lo_e, hi_e = score.bootstrap(segs, v, draws=300)["pooled_ci95"]
    assert 0.0 < lo_e and hi_e < 1.0  # episodes give a much narrower interval
    assert score.task_average(segs[:12], v) == 0.5  # a: 10/10, b: 0/2, mean of the two


def test_episode_bootstrap_unchanged_by_refactor():
    segs = _segments()
    v = {s["segment_id"]: i % 2 == 0 for i, s in enumerate(segs)}
    assert score.bootstrap(segs, v, draws=200, seed=3) == score.bootstrap(segs, v, draws=200, seed=3, by="episode")
    assert compare.paired_bootstrap(segs, v, {}, draws=200)["pooled"] == compare.paired_bootstrap(segs, v, {}, draws=200, by="episode")["pooled"]


def test_judge_check_draw_balanced_blind_and_score(tmp_path):
    import csv as _csv
    from benchmark import judge_check
    segs = [{"segment_id": f"{t}/{i}", "episode_id": t, "subset": "s", "task": t, "label": f"g{t}{i}"}
            for t in "abcd" for i in range(6)]
    judged = [{"id": s["segment_id"], "gold_label": s["label"], "pred_label": "p" if i % 7 else "",
               "match": i % 2 == 0} for i, s in enumerate(segs)]
    rng = judge_check.random.Random(0)
    picked = judge_check.draw_set("x", segs, judged, 8, "task", rng)
    assert len(picked) == 8 and sum(p["judge_match"] for p in picked) == 4
    assert all(p["pred_label"] for p in picked)
    assert len({p["task"] for p in picked if p["judge_match"]}) == 4  # spread over the four tasks
    for i, p in enumerate(picked, 1):
        p["row"] = i
    sheets = {"r1": {p["row"]: p["judge_match"] for p in picked}, "r2": {p["row"]: True for p in picked}}
    rep = judge_check.report(picked, sheets)
    assert rep["x"]["r1"]["kappa"] == 1.0 and rep["x"]["rater_vs_rater"]["agreement"] == 0.5
    sheet = tmp_path / "s.csv"
    with sheet.open("w", newline="", encoding="utf-8") as fh:
        w = _csv.DictWriter(fh, fieldnames=judge_check.SHEET_FIELDS)
        w.writeheader()
        w.writerow({"row": 1, "task": "t", "gold_label": "g", "pred_label": "p", "match": "Y"})
        w.writerow({"row": 2, "task": "t", "gold_label": "g", "pred_label": "p", "match": "n"})
    assert judge_check.read_sheet(sheet) == {1: True, 2: False}
    with pytest.raises(ValueError):
        judge_check.report(picked, {"r1": {1: True}})
    assert set(judge_check.SHEET_FIELDS) == {"row", "task", "gold_label", "pred_label", "match"}  # no verdict, no set


def test_report_four_cells(tmp_path):
    from benchmark import report
    def put(testset, mode, name, score):
        d = tmp_path / testset / mode / name
        d.mkdir(parents=True)
        (d / "score.json").write_text(json.dumps(score), encoding="utf-8")
    put("wgo", "task", "m", {"subset_avg": 0.5, "subset_avg_ci95": [0.44, 0.56], "pooled": 0.4, "pooled_ci95": [0, 1]})
    put("fineart100", "notask", "m", {"pooled": 0.3, "pooled_ci95": [0.25, 0.35], "unjudged": 2})
    text = report.table(report.collect(tmp_path))
    row = text.splitlines()[2]
    assert row == "| m | — | 50.0 [44.0, 56.0] | — | — | 30.0 [25.0, 35.0] (2 unjudged) |"  # no score without 4 cells


def test_report_score_is_mean_of_four_cells():
    from benchmark import report
    cells = {("wgo", "task"): {"subset_avg": 0.5}, ("wgo", "notask"): {"subset_avg": 0.3},
             ("fineart100", "task"): {"pooled": 0.2}, ("fineart100", "notask"): {"pooled": 0.1}}
    assert report.point_score(cells) == pytest.approx(0.275)
    assert report.point_score({k: v for k, v in cells.items() if k != ("wgo", "notask")}) is None


def test_report_score_bootstrap_shared_draws():
    from benchmark import report
    wgo = [{"segment_id": f"w{e}/{i}", "episode_id": f"w{e}", "subset": sub, "task": "t"}
           for e, sub in enumerate(["a", "a", "b", "b"]) for i in range(3)]
    fa = [{"segment_id": f"f{e}/{i}", "episode_id": f"f{e}", "subset": "fineart", "task": f"T{e % 2}"}
          for e in range(4) for i in range(3)]
    segs = {"wgo": wgo, "fineart100": fa}
    good = {c: {s["segment_id"]: (not s["segment_id"].endswith("/0")) for s in segs[c[0]]} for c in report.CELLS}
    v = {"a": good, "b": good, "c": {c: {} for c in report.CELLS}}
    out = report.score_bootstrap(segs, v, draws=200, seed=1, ref="a")
    assert out["paired"]["b"] == {"diff": 0.0, "ci95": [0.0, 0.0], "clear": False}  # same labels, same draws
    assert out["labelers"]["c"]["score"] == 0.0 and out["paired"]["c"]["clear"] is True
    lo, hi = out["labelers"]["a"]["ci95"]
    assert lo <= out["labelers"]["a"]["score"] <= hi
    assert report.score_bootstrap(segs, v, draws=200, seed=1, ref="a") == out  # deterministic


def test_fineart_drop_excluded_keeps_ids():
    from benchmark.fineart_prepare import drop_excluded, segment_rows
    segs = [{"start_sec": 0, "end_sec": 1, "label": "Put the cup on the shelf"},
            {"start_sec": 1, "end_sec": 2, "label": "Return to Home Position"},
            {"start_sec": 2, "end_sec": 3, "label": "Put the bowl in the bin"}]
    rows, dropped = drop_excluded(segment_rows(7, "t", segs, "v.mp4"), ["return to home position"])
    assert dropped == 1
    assert [r["segment_id"] for r in rows] == ["fineart_000007/000", "fineart_000007/002"]


def test_fineart_spec_excludes_home_position():
    spec = json.loads((Path(__file__).resolve().parents[1] / "specs" / "fineart100_episodes.json").read_text(encoding="utf-8"))
    assert spec["excluded_labels"] == ["Return to Home Position"]
