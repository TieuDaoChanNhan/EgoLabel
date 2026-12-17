"""Checks behind "the two RoboCerebra policies differ only in their instruction".

  l40  (machine with the labeler's training split and test sets):  python3 clean_check.py l40
  rlds (machine with the RLDS data of the labeler's policy):       python clean_check.py rlds <labels.jsonl of B>
Each prints one JSON object; results/clean_check.json is the two merged.
"""
import glob
import json
import os
import re
import sys

H = os.path.expanduser("~")
INDEX = H + "/rc/gold/index.jsonl"


def norm(s):
    return " ".join("".join(c if c.isalnum() else " " for c in s.lower()).split())


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def spread(durations):
    d = sorted(durations)
    q = lambda p: round(d[int(p * (len(d) - 1))], 1)
    return {"n": len(d), "p10": q(0.1), "median": q(0.5), "p90": q(0.9)}


def l40():
    rc = rows(INDEX)
    preds = {r["segment_id"]: r for r in rows(H + "/rc/labels/B/preds.jsonl")}
    test = {os.path.basename(os.path.dirname(f)): rows(f) for f in glob.glob(H + "/bw/data/*/segments.jsonl")}
    return {
        "steps": len(rc),
        "step_sentence_inside_task": sum(norm(r["instruction"]) in norm(r["task"]) for r in rc),
        "labeler_equals_dataset": sum(norm(preds[r["episode_id"]]["label"]) == norm(r["instruction"]) for r in rc),
        "dataset_sentences_with_region_tag": sum(bool(re.search(r"\[.*\]", r["instruction"])) for r in rc),
        "seconds": {
            "robocerebra": spread([r["n"] / 20 for r in rc]),  # 20 Hz control, no-op frames dropped
            "train": spread([r["duration"] for r in rows(H + "/v4/data/split/sft.jsonl")]),
            "wgo": spread([r["end_sec"] - r["start_sec"] for r in test["wgo"]]),
            "fineart": spread([r["end_sec"] - r["start_sec"] for r in test["fineart100"]]),
        },
    }


def rlds(labels_path):
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import tensorflow as tf

    lab = {r["episode_id"]: r["instruction"] for r in rows(labels_path)}
    ids = {f"{r['case']}#{r['k']}": r["episode_id"] for r in rows(INDEX)}
    seen = {}
    for f in sorted(glob.glob(H + "/rc/ours/rlds/libero_10_no_noops/1.0.0/*.tfrecord-*")):
        for raw in tf.data.TFRecordDataset(f):
            x = tf.train.Example.FromString(raw.numpy()).features.feature
            key = x["episode_metadata/file_path"].bytes_list.value[0].decode()
            (seen[key],) = {t.decode() for t in x["steps/language_instruction"].bytes_list.value}
    return {"policy_episodes": len(seen),
            "policy_sentence_equals_labeler": sum(seen[k] == lab.get(ids[k]) for k in seen)}


print(json.dumps(rlds(sys.argv[2]) if sys.argv[1] == "rlds" else l40()))
