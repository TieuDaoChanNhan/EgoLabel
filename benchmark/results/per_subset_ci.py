"""Per-subset accuracy with 95% episode-bootstrap intervals for every committed zero-shot run.

    python benchmark/results/per_subset_ci.py

Reads only the committed `judged.jsonl` files, so it needs neither the dataset nor a GPU. A
segment id has the form `<episode_id>/<index>` and the subset is the episode id without its
number (`galaxea_002/004` -> episode `galaxea_002`, subset `galaxea`), exactly as
`wgo_prepare.py` builds them. Each subset is scored with `benchmark.score` unchanged, which is
the same as running `python -m benchmark.score --subset <name>`. Segments are ordered as in the dataset
(subsets, then episodes by number), which reproduces the committed intervals digit for digit. Writes `per_subset_ci.json`
next to this file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

from benchmark.score import accuracies, bootstrap  # noqa: E402

RUNS = {
    "Qwen/Qwen3.6-27B": "zeroshot-v1/zs-qwen36-27b/judged.jsonl",
    "cyankiwi/Qwen3.8-27B-AWQ-INT4": "zeroshot-v1/zs-qwen38-27b/judged.jsonl",
    "nvidia/flora-captioner": "zeroshot-flora/judged.jsonl",
    "Qwen/Qwen3-VL-8B-Instruct": "zeroshot-v1/zs-qwen3vl8b/judged.jsonl",
    "Qwen/Qwen3-VL-4B-Instruct": "zeroshot-small/judged/zs-qwen3vl4b_judged.jsonl",
    "Qwen/Qwen3-VL-2B-Instruct": "zeroshot-small/judged/zs-qwen3vl2b_judged.jsonl",
}
SUBSETS = ["homer", "robointer_droid", "galaxea"]  # order of the subsets in the dataset


def segments_from_ids(ids: list[str]) -> list[dict[str, str]]:
    rows = []
    for sid in ids:
        episode = sid.split("/")[0]
        rows.append({"segment_id": sid, "episode_id": episode, "subset": episode.rpartition("_")[0]})
    # Same order as `wgo_prepare.py` writes segments.jsonl (subsets in dataset order, episodes
    # by number). Bootstrap draws depend on this order, so it must match the original runs.
    return sorted(rows, key=lambda r: (SUBSETS.index(r["subset"]), int(r["episode_id"].rpartition("_")[2]), r["segment_id"]))


def main() -> int:
    out: dict[str, dict[str, dict]] = {}
    for model, rel in RUNS.items():
        judged = [json.loads(line) for line in (HERE / rel).read_text(encoding="utf-8").splitlines() if line]
        verdicts = {r["id"]: bool(r["match"]) for r in judged}
        segments = segments_from_ids([r["id"] for r in judged])
        out[model] = {}
        for subset in SUBSETS:
            segs = [s for s in segments if s["subset"] == subset]
            acc = accuracies(segs, verdicts)
            out[model][subset] = {
                "episodes": len({s["episode_id"] for s in segs}),
                "match": acc["match"],
                "n": acc["n"],
                "acc": round(acc["pooled"], 4),
                "ci95": bootstrap(segs, verdicts)["pooled_ci95"],
            }
        line = "  ".join(f"{k} {100 * v['acc']:.1f} {v['ci95']}" for k, v in out[model].items())
        print(f"{model:32s} {line}")
    (HERE / "per_subset_ci.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
