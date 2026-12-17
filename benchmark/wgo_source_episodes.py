"""List the source episode of every WGO-Bench episode, per subset, from the dataset's own `metadata`.

    python -m benchmark.wgo_source_episodes --out results/wgo_source_episodes.json

Reads only the `id` and `metadata` columns of the pinned annotations parquet (column projection,
so the videos are not downloaded) and writes, for each subset, the metadata of each episode and the
distinct values of any field that looks like a source dataset or source episode id. Training data
drawn from the same source datasets should exclude these episodes.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .wgo_prepare import DATASET, PARQUET, REVISION, subset_of


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--revision", default=REVISION)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    with fs.open(f"datasets/{DATASET}@{args.revision}/{PARQUET}", "rb") as f:
        table = pq.ParquetFile(f).read(columns=["id", "metadata"])

    by_subset: dict[str, list[dict]] = defaultdict(list)
    for row in table.to_pylist():
        meta = row["metadata"]
        if isinstance(meta, str):
            try:
                meta = json.loads(meta)
            except json.JSONDecodeError:
                meta = {"raw": meta}
        by_subset[subset_of(str(row["id"]))].append({"id": row["id"], "metadata": meta})

    summary = {}
    for subset, rows in sorted(by_subset.items()):
        keys = sorted({k for r in rows if isinstance(r["metadata"], dict) for k in r["metadata"]})
        source_like = [k for k in keys if any(w in k.lower() for w in ("source", "dataset", "episode", "origin", "repo"))]
        summary[subset] = {
            "n_episodes": len(rows),
            "metadata_keys": keys,
            "source_like_values": {k: sorted({str(r["metadata"].get(k)) for r in rows if isinstance(r["metadata"], dict)})[:200]
                                   for k in source_like},
        }

    out = {"dataset": DATASET, "revision": args.revision, "summary": summary, "episodes": by_subset}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
