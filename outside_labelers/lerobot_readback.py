"""Read lerobot-annotate's subtasks back and match them to the WGO-Bench gold segments.

lerobot-annotate cuts each episode into subtasks itself, so its pieces do not line up with the gold
segments. For every gold segment this picks the predicted subtask that overlaps it most in time
(ties: the earlier one) and uses that subtask's text as the label. The result is a benchmark-format
preds.jsonl, so `python -m benchmark.judge --preds ...` scores it like every other labeler.

It also reports how well the cuts agree, which the per-segment labelers never had to do:
  - iou:          time IoU of the chosen subtask with the gold segment
  - gold_covered: share of the gold segment covered by the chosen subtask
  - boundary F1:  gold internal boundaries matched one-to-one to predicted ones within 0.5 / 1 / 2 s

Subtasks are read from the annotated dataset's `language_persistent` column with lerobot's own
`reconstruct_subtask_spans` (the last span ends at the episode's last frame).

    python lerobot_readback.py --root $WGO --annotated $EXT/lerobot_wgo_annotated_qwen36-27b \
        --out $RUNS/lerobot_annotate_qwen36-27b/preds.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def best_span(g0: float, g1: float, spans: list[dict]) -> tuple[dict | None, float]:
    best, best_ov = None, 0.0
    for s in spans:  # spans are sorted by start, so ">" keeps the earlier one on ties
        ov = overlap(g0, g1, s["start"], s["end"])
        if ov > best_ov:
            best, best_ov = s, ov
    return best, best_ov


def boundary_f1(gold: list[float], pred: list[float], tol: float) -> tuple[int, int, int]:
    """Greedy one-to-one matching of boundaries within tol; returns (hits, n_gold, n_pred)."""
    used, hits = set(), 0
    for g in gold:
        cands = [(abs(p - g), i) for i, p in enumerate(pred) if i not in used and abs(p - g) <= tol]
        if cands:
            used.add(min(cands)[1])
            hits += 1
    return hits, len(gold), len(pred)


def spans_from_dataset(ds_root: Path) -> dict[int, list[dict]]:
    """episode_index -> [{text, start, end}] from the annotated dataset."""
    import pyarrow.parquet as pq
    from lerobot.annotations.steerable_pipeline.reader import reconstruct_subtask_spans

    out: dict[int, list[dict]] = {}
    for path in sorted((ds_root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        if "language_persistent" not in table.column_names:
            continue
        eps = table.column("episode_index").to_pylist()
        ts = table.column("timestamp").to_pylist()
        first: dict[int, int] = {}
        last_t: dict[int, float] = {}
        for i, (e, t) in enumerate(zip(eps, ts, strict=True)):
            first.setdefault(e, i)
            last_t[e] = t
        col = table.column("language_persistent")
        for e, i in first.items():
            rows = col[i].as_py() or []
            out[e] = reconstruct_subtask_spans(rows, episode_end_t=last_t[e])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="output root of benchmark.wgo_prepare")
    ap.add_argument("--annotated", type=Path, required=True, help="dir with one annotated dataset per subset")
    ap.add_argument("--out", type=Path, required=True, help="preds.jsonl for benchmark.judge")
    ap.add_argument("--spans-out", type=Path, default=None, help="all predicted spans (default next to --out)")
    args = ap.parse_args()

    gold = read_jsonl(args.root / "segments.jsonl")
    by_ep: dict[str, list[dict]] = defaultdict(list)
    for s in gold:
        by_ep[s["episode_id"]].append(s)

    preds, all_spans, stats = [], [], defaultdict(lambda: defaultdict(float))
    for ds_root in sorted(p for p in args.annotated.iterdir() if (p / "episode_map.json").exists()):
        ep_map = json.loads((ds_root / "episode_map.json").read_text())
        spans_by_index = spans_from_dataset(ds_root)
        for m in ep_map["episodes"]:
            ep, subset = m["episode_id"], m["subset"]
            spans = sorted(spans_by_index.get(m["episode_index"], []), key=lambda s: s["start"])
            all_spans.extend({"episode_id": ep, "subset": subset, **s} for s in spans)
            segs = sorted(by_ep[ep], key=lambda s: s["start_sec"])
            st = stats[subset]
            st["episodes"] += 1
            st["episodes_without_spans"] += not spans
            st["gold_segments"] += len(segs)
            st["pred_segments"] += len(spans)
            for s in segs:
                g0, g1 = float(s["start_sec"]), float(s["end_sec"])
                b, ov = best_span(g0, g1, spans)
                label = (b or {}).get("text", "").strip()
                iou = ov / (max(g1, b["end"]) - min(g0, b["start"])) if b else 0.0
                covered = ov / (g1 - g0) if g1 > g0 else 0.0
                st["iou_sum"] += iou
                st["covered_sum"] += covered
                preds.append({
                    "segment_id": s["segment_id"], "label": label, "json_ok": True, "failed": not label,
                    "raw": label, "pred_start": (b or {}).get("start"), "pred_end": (b or {}).get("end"),
                    "iou": round(iou, 4), "gold_covered": round(covered, 4),
                    "n_pred_overlapping": sum(overlap(g0, g1, x["start"], x["end"]) > 0 for x in spans),
                    "model": "lerobot-annotate",
                })
            gb = [float(s["start_sec"]) for s in segs[1:]]  # internal boundaries only
            pb = [float(x["start"]) for x in spans[1:]]
            for tol in (0.5, 1.0, 2.0):
                h, ng, npred = boundary_f1(gb, pb, tol)
                st[f"hits@{tol}"] += h
                st["gold_boundaries"] += ng if tol == 0.5 else 0
                st["pred_boundaries"] += npred if tol == 0.5 else 0

    write_jsonl(args.out, preds)
    write_jsonl(args.spans_out or args.out.with_name("spans.jsonl"), all_spans)
    summary = {}
    for subset, st in sorted(stats.items()):
        n = max(1.0, st["gold_segments"])
        row = {"episodes": int(st["episodes"]), "episodes_without_spans": int(st["episodes_without_spans"]),
               "gold_segments": int(st["gold_segments"]), "pred_segments": int(st["pred_segments"]),
               "mean_iou": round(st["iou_sum"] / n, 3), "mean_gold_covered": round(st["covered_sum"] / n, 3)}
        for tol in (0.5, 1.0, 2.0):
            p = st[f"hits@{tol}"] / max(1.0, st["pred_boundaries"])
            r = st[f"hits@{tol}"] / max(1.0, st["gold_boundaries"])
            row[f"boundary_f1@{tol}s"] = round(2 * p * r / (p + r), 3) if p + r else 0.0
        summary[subset] = row
    (args.out.with_name("boundaries.json")).write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"preds": len(preds), "missing_label": sum(p["failed"] for p in preds), "by_subset": summary}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
