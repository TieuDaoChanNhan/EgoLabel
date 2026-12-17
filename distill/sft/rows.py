"""Builds the per-arm training row list: the `human` arm uses the original label straight from the
training split; the `cleaned` arm uses the teacher's rewrite of the same segment, read from the
cleaned-labels file (`--labels-cleaned`, one row per segment_id). A segment whose cleaned label
failed or came back empty is dropped from both arms, so the two arms always train on the exact
same segment set, in the same `order`. A label that was *not* valid JSON but still had a usable
`label` field extracted (the parser's fallback) is kept; only an empty or failed label drops a
segment.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import read_jsonl  # noqa: E402

ARMS = ("human", "cleaned")


def load_label_lookup(path: Path) -> dict[str, dict[str, Any]]:
    if str(path).endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
    else:
        rows = read_jsonl(path)
    return {r["segment_id"]: r for r in rows}


def usable_segment_ids(train_rows: list[dict[str, Any]], label_lookups: dict[str, dict[str, dict[str, Any]]]) -> set[str]:
    """Segment ids present in train_rows whose cleaned label is present and non-empty (the human
    label has no failure mode). `json_ok` is NOT required: a label the parser extracted as a
    fallback from a non-JSON reply is still usable as long as it isn't empty and `failed` is
    False. Without a cleaned-labels file, every segment is usable."""
    ids = {r["segment_id"] for r in train_rows}
    lookup = label_lookups.get("cleaned")
    if lookup is not None:
        ids &= {
            seg_id for seg_id, row in lookup.items()
            if not row.get("failed") and row.get("label")
        }
    return ids


def rows_for_arm(train_rows: list[dict[str, Any]], usable_ids: set[str], arm: str,
                  label_lookups: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """[{"segment_id", "order", "task", "label"}, ...] sorted by `order`, restricted to
    usable_ids, with `label` taken from the original train row (human) or the cleaned labels."""
    kept = [r for r in train_rows if r["segment_id"] in usable_ids]
    kept.sort(key=lambda r: r["order"])
    out = []
    for r in kept:
        if arm == "human":
            label = r["label"]
        elif arm == "cleaned":
            label = label_lookups["cleaned"][r["segment_id"]]["label"]
        else:
            raise ValueError(f"unknown arm: {arm!r}")
        out.append({"segment_id": r["segment_id"], "order": r["order"], "task": r["task"],
                     "source": r["source"], "label": label, "task_dropped": bool(r.get("task_dropped", False))})
    return out


def dropped_segment_ids(train_rows: list[dict[str, Any]], usable_ids: set[str]) -> list[str]:
    return [r["segment_id"] for r in train_rows if r["segment_id"] not in usable_ids]
