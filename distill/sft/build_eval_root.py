"""Build a `benchmark/label.py`-compatible root from the project's own validation (or test) files,
so scoring can call `benchmark.label`, `benchmark.judge`, `benchmark.score` and `benchmark.compare`
unmodified, exactly as for WGO-Bench. Adds a `subset` field (= `source`) to every row, which gives
the equal-weight average over sources; everything else is passed through unchanged.

    python build_eval_root.py --val val_hdepic.jsonl val_robointer.jsonl val_galaxea.jsonl \
        --out-root <dir>/eval_val

Label with `python -m benchmark.label --root <dir>/eval_val --frames-root <frames> ...`, which reads
the cached frames and needs no video. The older video layout (symlinks under videos/) is still
available with --hdepic-raw-dir / --robointer-primary-dir.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import read_jsonl, write_jsonl  # noqa: E402


def hdepic_video_link_name(row: dict[str, Any]) -> str:
    """The flat filename the `video` field expects under videos/hdepic/, e.g.
    'videos/hdepic/P09-20240623-120359.mp4' -> 'P09-20240623-120359.mp4'."""
    return Path(row["video"]).name


def add_subset(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**r, "subset": r["source"]} for r in rows]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", type=Path, nargs="*", default=[])
    ap.add_argument("--val-hdepic", type=Path, default=None, help="older two-source form")
    ap.add_argument("--val-robointer", type=Path, default=None, help="older two-source form")
    ap.add_argument("--hdepic-raw-dir", type=Path, default=None)
    ap.add_argument("--robointer-primary-dir", type=Path, default=None)
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()

    files = list(args.val) + [p for p in (args.val_hdepic, args.val_robointer) if p is not None]
    if not files:
        ap.error("give --val (or --val-hdepic/--val-robointer)")
    rows = add_subset([r for f in files for r in read_jsonl(f)])
    write_jsonl(args.out_root / "segments.jsonl", rows)

    n_linked = 0
    if args.hdepic_raw_dir is not None:
        hdepic_dir = args.out_root / "videos" / "hdepic"
        hdepic_dir.mkdir(parents=True, exist_ok=True)
        for r in rows:
            if r["source"] != "hdepic":
                continue
            episode_id = r["episode_id"]
            target = hdepic_dir / f"{episode_id}.mp4"
            if not target.exists():
                target.symlink_to(args.hdepic_raw_dir / episode_id[:3] / f"{episode_id}.mp4")
                n_linked += 1
    if args.robointer_primary_dir is not None:
        link = args.out_root / "videos" / "robointer"
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.exists():
            link.symlink_to(args.robointer_primary_dir)

    by_source: dict[str, int] = {}
    for r in rows:
        by_source[r["source"]] = by_source.get(r["source"], 0) + 1
    print(f"BUILD_EVAL_ROOT|segments={len(rows)} by_source={by_source} hdepic_videos_linked={n_linked}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
