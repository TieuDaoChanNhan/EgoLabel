"""Download FineART-100 at a pinned revision and write one mp4 per episode plus segments.jsonl.

    python -m benchmark.fineart_prepare --root ../data/fineart100

FineART-100 is 100 episodes of lerobot/FineART (CC-BY-4.0) over 25 tasks (1 to 10 episodes per task),
listed in specs/fineart100_episodes.json. Only the files these episodes use are downloaded: the episode table, one
top-camera video per episode, and the subtask annotations read from the data files by byte range.

Writes the same layout as wgo_prepare, so label, judge and score work unchanged:
    <root>/videos/fineart/<episode_id>.mp4
    <root>/segments.jsonl   segment_id, episode_id, subset ("fineart"), video, start_sec, end_sec, task, label
    <root>/manifest.json    revision, camera, counts, per-episode video size

The human subtasks carry start times only. Each segment ends where the next one starts and the last one
ends at the end of the episode, so the segments of an episode leave no gaps. `label` is the human
subtask label; the labeler never reads it (see label.py). `task` is the episode's task from the dataset.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from typing import Any

from .common import write_jsonl

EPISODES_FILE = Path(__file__).parent / "specs" / "fineart100_episodes.json"
SUBSET = "fineart"


def load_spec(path: Path = EPISODES_FILE) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def episode_id(index: int) -> str:
    return f"fineart_{index:06d}"


def check_selection(indices: list[int], task_of: dict[int, str], excluded: list[int],
                    episodes: int = 100, tasks: int = 25) -> Counter:
    """The episode list: `episodes` distinct episodes over `tasks` tasks, none from the excluded (public
    sample) set. Returns the number of episodes per task; tasks are not equally represented."""
    if len(set(indices)) != len(indices) or len(indices) != episodes:
        raise ValueError(f"expected {episodes} distinct episodes, got {len(set(indices))} of {len(indices)}")
    overlap = sorted(set(indices) & set(excluded))
    if overlap:
        raise ValueError(f"episodes from the excluded sample set: {overlap}")
    counts = Counter(task_of[i] for i in indices)
    if len(counts) != tasks:
        raise ValueError(f"expected {tasks} tasks, got {len(counts)}")
    return counts


def subtasks_of(persistent: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The human subtasks of an episode from its `language_persistent` value: [{"start", "text"}]."""
    return [{"start": float(m["timestamp"]), "text": str(m.get("content") or "").strip()}
            for m in persistent or [] if m.get("style") == "subtask"]


def segments_from_starts(subtasks: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    """[{"start", "text"}] -> [{"start_sec", "end_sec", "label"}], each ending where the next starts.
    Zero-length segments and empty labels are dropped."""
    items = sorted(subtasks, key=lambda s: s["start"])
    ends = [s["start"] for s in items[1:]] + [float(duration)]
    return [{"start_sec": round(s["start"], 3), "end_sec": round(e, 3), "label": s["text"]}
            for s, e in zip(items, ends) if e > s["start"] and s["text"]]


def segment_rows(index: int, task: str, segments: list[dict[str, Any]], video: str) -> list[dict[str, Any]]:
    eid = episode_id(index)
    return [{"segment_id": f"{eid}/{i:03d}", "episode_id": eid, "subset": SUBSET, "video": video,
             "start_sec": s["start_sec"], "end_sec": s["end_sec"], "task": task, "label": s["label"]}
            for i, s in enumerate(segments)]


def drop_excluded(rows: list[dict[str, Any]], labels: list[str]) -> tuple[list[dict[str, Any]], int]:
    """Rows whose label is not in `labels` (case-insensitive), and how many were dropped.
    Segment ids keep their position in the full episode, so ids are stable whatever is excluded."""
    skip = {x.strip().lower() for x in labels}
    kept = [r for r in rows if r["label"].strip().lower() not in skip]
    return kept, len(rows) - len(kept)


def read_persistent(fs: Any, path: str, row: int) -> tuple[int, list[dict[str, Any]]]:
    """(episode_index, language_persistent) of one row of a data file, reading only its row group."""
    import pyarrow.parquet as pq

    with fs.open(path, "rb") as fh:
        pf = pq.ParquetFile(fh)
        start = 0
        for g in range(pf.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            if row < start + n:
                t = pf.read_row_group(g, columns=["episode_index", "language_persistent"]).slice(row - start, 1)
                r = t.to_pylist()[0]
                return int(r["episode_index"]), r["language_persistent"]
            start += n
    raise IndexError(f"row {row} not in {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--episodes", type=Path, default=EPISODES_FILE)
    args = ap.parse_args()

    import pandas as pd
    from huggingface_hub import HfFileSystem, hf_hub_download

    spec = load_spec(args.episodes)
    repo, rev, cam = spec["dataset"], spec["revision"], spec["camera"]
    indices = spec["episode_indices"]
    get = lambda f: hf_hub_download(repo, f, repo_type="dataset", revision=rev)  # noqa: E731
    info = json.loads(Path(get("meta/info.json")).read_text(encoding="utf-8"))
    fps = float(info["fps"])
    episodes = pd.concat(pd.read_parquet(get(f)) for f in spec["episode_tables"]).set_index("episode_index")
    task_of = {i: episodes.loc[i, "tasks"][0] for i in indices}
    per_task = check_selection(indices, task_of, spec["excluded_episode_indices"])

    fs = HfFileSystem()
    file_start: dict[tuple[int, int], int] = {}  # first dataset index of each data file
    for _, e in episodes.iterrows():
        key = (int(e["data/chunk_index"]), int(e["data/file_index"]))
        file_start[key] = min(file_start.get(key, 1 << 62), int(e["dataset_from_index"]))

    rows: list[dict[str, Any]] = []
    sizes: dict[str, int] = {}
    vdir = args.root / "videos" / SUBSET
    vdir.mkdir(parents=True, exist_ok=True)
    for n, i in enumerate(indices, 1):
        e = episodes.loc[i]
        if float(e[f"videos/{cam}/from_timestamp"]) != 0.0:
            raise ValueError(f"episode {i}: video does not start at 0 in its file; cutting is not implemented")
        key = (int(e["data/chunk_index"]), int(e["data/file_index"]))
        data_path = f"datasets/{repo}@{rev}/" + info["data_path"].format(chunk_index=key[0], file_index=key[1])
        got, persistent = read_persistent(fs, data_path, int(e["dataset_from_index"]) - file_start[key])
        if got != i:
            raise ValueError(f"episode {i}: data row belongs to episode {got}")
        duration = int(e["length"]) / fps
        segs = segments_from_starts(subtasks_of(persistent), duration)
        if not segs:
            raise ValueError(f"episode {i}: no subtasks")
        src = get(info["video_path"].format(video_key=cam, chunk_index=int(e[f"videos/{cam}/chunk_index"]),
                                            file_index=int(e[f"videos/{cam}/file_index"])))
        dst = vdir / f"{episode_id(i)}.mp4"
        shutil.copyfile(src, dst)
        sizes[episode_id(i)] = dst.stat().st_size
        rows += segment_rows(i, task_of[i], segs, dst.relative_to(args.root).as_posix())
        print(f"PREP|{n}/{len(indices)} {episode_id(i)} segments={len(segs)} task={task_of[i]!r}", flush=True)

    rows, dropped = drop_excluded(rows, spec.get("excluded_labels", []))
    write_jsonl(args.root / "segments.jsonl", rows)
    manifest = {"dataset": repo, "revision": rev, "camera": cam, "fps": fps, "episodes": len(indices),
                "segments": len(rows), "excluded_segments": dropped, "tasks": len(per_task), "episodes_per_task": dict(per_task.most_common()), "video_bytes": sizes}
    (args.root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"PREP|done episodes={len(indices)} segments={len(rows)} excluded={dropped} tasks={manifest['tasks']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
