"""What the student's relabeling changed, in the training labels and on FineART-100. Runs where the training labels
live (they are derived from the source datasets and are not redistributed); writes one small JSON that is committed
as raw/v4/relabel_analysis.json.

    python analysis_relabel.py --split sft.jsonl --teacher teacher_labels.jsonl --relabel relabel_labels.jsonl \
        --fineart fineart100/segments.jsonl --judged-teacher <run>/judged.jsonl --judged-relabel <run>/judged.jsonl \
        --out relabel_analysis.json
"""

import argparse
import json
import re
from pathlib import Path

PICK = re.compile(r"^\s*(pick|grasp|grab|lift|take)\b", re.I)
PLACE = re.compile(r"^\s*(place|put|set|insert|move|transfer|position|arrange|stack|align|hang|drop)\b", re.I)
PLACE_ANY = re.compile(r"\b(place|put|set|insert|move|transfer|position|arrange|stack|align|hang|drop)\b", re.I)
BINS = [(0, 5, "<5 s"), (5, 10, "5-10 s"), (10, 20, "10-20 s"), (20, 1e9, ">=20 s")]


def rows(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    for a in ("split", "teacher", "relabel", "fineart", "judged-teacher", "judged-relabel", "out"):
        ap.add_argument("--" + a, type=Path, required=True)
    a = ap.parse_args()
    teacher = {r["segment_id"]: r["label"] for r in rows(a.teacher) if r.get("label") and not r.get("failed")}
    relabel = {r["segment_id"]: r["label"] for r in rows(a.relabel)}
    ids = [i for i in relabel if i in teacher]
    n = len(ids)
    pct = lambda k: round(100 * k / n, 1)
    out = {"training": {
        "segments": n, "sft_split_rows": len(rows(a.split)),
        "changed_pct": pct(sum(relabel[i].strip().lower() != teacher[i].strip().lower() for i in ids)),
        "pick_to_place": sum(bool(PICK.match(teacher[i])) and bool(PLACE.match(relabel[i])) for i in ids),
        "place_to_pick": sum(bool(PLACE.match(teacher[i])) and bool(PICK.match(relabel[i])) for i in ids),
        "starts_place_teacher_pct": pct(sum(bool(PLACE.match(teacher[i])) for i in ids)),
        "starts_place_relabel_pct": pct(sum(bool(PLACE.match(relabel[i])) for i in ids)),
    }}
    seg = {r["segment_id"]: r for r in rows(a.fineart)}
    out["fineart_gold_starts_pick_pct"] = round(100 * sum(bool(PICK.match(s["label"])) for s in seg.values()) / len(seg), 1)
    out["fineart_task"] = {}
    for name, p in (("teacher_labels", a.judged_teacher), ("relabeled", a.judged_relabel)):
        j = rows(p)
        bins = {b[2]: [0, 0] for b in BINS}
        for r in j:
            d = seg[r["id"]]["end_sec"] - seg[r["id"]]["start_sec"]
            b = next(x[2] for x in BINS if x[0] <= d < x[1])
            bins[b][0] += bool(r["match"]); bins[b][1] += 1
        out["fineart_task"][name] = {
            "pick_only_pct": round(100 * sum(bool(PICK.match(r["pred_label"])) and not PLACE_ANY.search(r["pred_label"])
                                             for r in j) / len(j), 1),
            "accuracy_by_duration": {k: {"acc": round(100 * v[0] / v[1], 1), "n": v[1]} for k, v in bins.items()},
        }
    a.out.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
