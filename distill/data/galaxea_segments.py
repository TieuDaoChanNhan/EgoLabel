"""Candidate segments of the Galaxea Open-World Dataset, from its annotations only.

    python distill/data/galaxea_segments.py --repo OpenGalaxea/Galaxea-Open-World-Dataset \
        --revision <pinned> --work /work/galaxea --seed 0 \
        --out candidates.jsonl --filter-report filter_report.json

The dataset is 227 task-level `lerobot/*.tar.gz` archives (LeRobot v2.1). Inside one archive the
episode parquets and `meta/` come before the videos, so this script streams each archive only up to
its first video, reads the per-frame annotation columns, and closes the stream: a few percent of
the bytes. Results per archive are cached in --work/scan/, so a rerun only scans what is missing.

Segments. `task_index` is the per-frame subtask annotation; its text in `meta/tasks.jsonl` is
"<Chinese>@<English>". A segment is one run of consecutive frames with the same `task_index`;
its label is the English part, its task the episode's coarse task (`coarse_task_index`). Runs are
dropped when the text has no English part or is a placeholder ("null", "qualified", ...), when the
run is shorter than 0.5 s, or when its frames are not all rated "qualified" (`quality_index`).

Archives. A label repeats across the episodes of one task, and build_splits.py keeps at most 10
segments per label, so what an archive adds is its distinct labels, not its episode count. Archives
are chosen greedily by capped segments added per GB until the capped total reaches --target
(default 1.5 x (13,333 + 300)) or the next archive would pass --max-gb (default 600); only their
segments are written. Every archive must later be
streamed whole for its videos, so this keeps the download small. `group_id` is the task name
(archive name without its date and number), so the same task never spans train and validation.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

REPO = "OpenGalaxea/Galaxea-Open-World-Dataset"
MIN_DURATION = 0.5
PLACEHOLDERS = {"", "null", "none", "qualified", "unqualified", "nan"}
COLS = ["frame_index", "episode_index", "task_index", "coarse_task_index", "quality_index"]


def list_archives(repo: str, revision: str | None) -> list[dict[str, Any]]:
    from huggingface_hub import HfApi
    out = []
    for f in HfApi().list_repo_tree(repo, repo_type="dataset", path_in_repo="lerobot", revision=revision):
        if getattr(f, "size", None) and f.path.endswith(".tar.gz"):
            out.append({"path": f.path, "gb": round(f.size / 1e9, 3)})
    return sorted(out, key=lambda r: r["path"])


def archive_name(path: str) -> str:
    return Path(path).name.removesuffix(".tar.gz")


def task_group(name: str) -> str:
    """Archive name without its date and trailing numbers: 'Clean_The_Sofa20250627_002' -> 'clean the sofa'."""
    base = re.sub(r"_?\d{8}(_\d+)*$", "", name)
    return base.replace("_", " ").strip().lower()


def open_stream(repo: str, path: str, revision: str | None):
    import requests
    from huggingface_hub import hf_hub_url
    from huggingface_hub.utils import build_hf_headers
    r = requests.get(hf_hub_url(repo, path, repo_type="dataset", revision=revision), headers=build_hf_headers(),
                     stream=True, timeout=120)
    r.raise_for_status()
    r.raw.decode_content = False
    return r


def scan_archive(repo: str, path: str, revision: str | None, max_bytes: int) -> dict[str, Any]:
    """Read parquets and meta of one archive, stopping at the first video member."""
    import pandas as pd
    tasks, frames, read, stopped = {}, [], 0, "end"
    with open_stream(repo, path, revision) as r, tarfile.open(fileobj=r.raw, mode="r|gz") as tar:
        for m in tar:
            read += m.size
            if m.isfile() and m.name.endswith(".mp4"):
                stopped = "first_video"
                break
            if read > max_bytes:
                stopped = "max_bytes"
                break
            if not m.isfile():
                continue
            if m.name.endswith("meta/tasks.jsonl"):
                for line in tar.extractfile(m).read().decode("utf-8").splitlines():
                    if line.strip():
                        t = json.loads(line)
                        tasks[int(t["task_index"])] = t["task"]
            elif m.name.endswith(".parquet") and "/data/" in m.name:
                df = pd.read_parquet(io.BytesIO(tar.extractfile(m).read()), columns=COLS)
                frames.append(df)
    df = pd.concat(frames) if frames else pd.DataFrame(columns=COLS)
    return {"tasks": tasks, "frames": df, "bytes_read": read, "stopped": stopped}


def english(text: str) -> str:
    return text.split("@", 1)[1].strip() if "@" in text else ""


def runs(values: list[int]) -> list[tuple[int, int, int]]:
    out, start = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[start]:
            out.append((values[start], start, i - 1))
            start = i
    return out


def archive_segments(name: str, scan: dict[str, Any], fps: float) -> tuple[list[dict[str, Any]], Counter]:
    tasks, df = scan["tasks"], scan["frames"]
    reasons: Counter = Counter()
    rows = []
    group = task_group(name)
    for ep, g in df.sort_values(["episode_index", "frame_index"]).groupby("episode_index"):
        ti, qi = g["task_index"].astype(int).tolist(), g["quality_index"].astype(int).tolist()
        coarse = Counter(g["coarse_task_index"].astype(int)).most_common(1)[0][0]
        task_text = tasks.get(coarse, "")
        task_text = english(task_text) or task_text
        for k, (t, a, b) in enumerate(runs(ti)):
            reasons["runs"] += 1
            text = tasks.get(t, "")
            label = english(text)
            if label.lower().strip(" .") in PLACEHOLDERS:
                reasons["no_english_label"] += 1
                continue
            dur = (b - a + 1) / fps
            if dur < MIN_DURATION:
                reasons["too_short"] += 1
                continue
            if any(tasks.get(q, "").strip().lower() != "qualified" for q in set(qi[a:b + 1])):
                reasons["not_qualified"] += 1
                continue
            frame0 = int(g["frame_index"].iloc[a])
            rows.append({
                "segment_id": f"galaxea/{name}/{int(ep):06d}/{k:02d}",
                "source": "galaxea",
                "episode_id": f"{name}/{int(ep):06d}",
                "group_id": group,
                "video": f"videos/galaxea/{name}/episode_{int(ep):06d}.mp4",
                "start_sec": round(frame0 / fps, 3),
                "end_sec": round((frame0 + (b - a + 1)) / fps, 3),
                "duration": round(dur, 3),
                "task": task_text,
                "label": label,
                "length_bucket": length_bucket(dur),
                "split": None,
                "src": {"archive": name, "episode_index": int(ep), "run_index": k, "task_index": int(t)},
            })
            reasons["kept"] += 1
    return rows, reasons


def length_bucket(d: float) -> str:
    return "<1s" if d < 1 else "1-2s" if d < 2 else "2-5s" if d < 5 else "5-15s" if d < 15 else ">15s"


def choose_archives(per_archive: dict[str, list[dict[str, Any]]], gb: dict[str, float], target: int,
                    cap: int, max_gb: float) -> list[str]:
    """Greedy: add the archive with the most capped segments per GB until the capped total reaches target."""
    taken: Counter = Counter()
    chosen: list[str] = []
    left = set(per_archive)

    def gain(a: str) -> int:
        c = Counter(r["label"].strip().lower() for r in per_archive[a])
        return sum(min(n, cap - taken[l]) for l, n in c.items() if taken[l] < cap)

    total = 0
    while left and total < target:
        best = max(left, key=lambda a: (gain(a) / max(gb[a], 0.05), a))
        g = gain(best)
        if g == 0 or sum(gb[n] for n in chosen) + gb[best] > max_gb:
            break
        for l, n in Counter(r["label"].strip().lower() for r in per_archive[best]).items():
            taken[l] = min(cap, taken[l] + n)
        total += g
        chosen.append(best)
        left.discard(best)
    return chosen


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--revision", default=None)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--target", type=int, default=int(1.5 * (13333 + 300)), help="capped segments to cover")
    ap.add_argument("--max-per-label", type=int, default=10, help="the cap build_splits.py applies")
    ap.add_argument("--max-gb", type=float, default=600.0, help="download budget for the chosen archives")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--max-scan-mb", type=int, default=2000, help="give up on an archive whose videos do not start by then")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--filter-report", type=Path, default=None)
    a = ap.parse_args()
    scan_dir = a.work / "scan"
    scan_dir.mkdir(parents=True, exist_ok=True)

    archives = list_archives(a.repo, a.revision)
    gb = {archive_name(x["path"]): x["gb"] for x in archives}

    def work(x: dict[str, Any]) -> str:
        name = archive_name(x["path"])
        cache = scan_dir / f"{name}.json"
        if cache.exists():
            return name
        s = scan_archive(a.repo, x["path"], a.revision, a.max_scan_mb * 2**20)
        rows, reasons = archive_segments(name, s, a.fps)
        cache.write_text(json.dumps({"rows": rows, "reasons": reasons, "bytes_read": s["bytes_read"],
                                     "stopped": s["stopped"], "n_episodes": int(s["frames"]["episode_index"].nunique())
                                     if len(s["frames"]) else 0}, ensure_ascii=False))
        return name

    with ThreadPoolExecutor(a.threads) as ex:
        futs = {ex.submit(work, x): x["path"] for x in archives}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                f.result()
                print(f"SCAN|{i}/{len(archives)} {futs[f]}", flush=True)
            except Exception as exc:  # noqa: BLE001 - one bad archive must not stop the scan
                print(f"SCAN|{i}/{len(archives)} {futs[f]} FAILED: {exc}", flush=True)

    per_archive, stats, reasons = {}, {}, Counter()
    for name in gb:
        cache = scan_dir / f"{name}.json"
        if not cache.exists():
            stats[name] = {"failed": True, "gb": gb[name]}
            continue
        c = json.loads(cache.read_text())
        per_archive[name] = c["rows"]
        reasons.update(c["reasons"])
        stats[name] = {"gb": gb[name], "episodes": c["n_episodes"], "segments": len(c["rows"]),
                       "distinct_labels": len({r["label"].strip().lower() for r in c["rows"]}),
                       "scan_mb": round(c["bytes_read"] / 2**20), "stopped": c["stopped"]}

    chosen = choose_archives({k: v for k, v in per_archive.items() if v}, gb, a.target, a.max_per_label, a.max_gb)
    rows = [r for name in chosen for r in per_archive[name]]
    random.Random(a.seed).shuffle(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))

    all_labels = Counter(r["label"].strip().lower() for v in per_archive.values() for r in v)
    capped_all = sum(min(n, a.max_per_label) for n in all_labels.values())
    chosen_labels = Counter(r["label"].strip().lower() for r in rows)
    report = {
        "repo": a.repo, "revision": a.revision, "n_archives": len(gb), "n_archives_scanned": len(per_archive),
        "n_archives_failed": len(gb) - len(per_archive),
        "all_archives": {"gb": round(sum(gb.values()), 1), "episodes": sum(s.get("episodes", 0) for s in stats.values()),
                         "segments": sum(len(v) for v in per_archive.values()), "distinct_labels": len(all_labels),
                         "segments_after_cap": capped_all, "task_groups": len({task_group(n) for n in gb})},
        "filter_funnel": dict(reasons),
        "target_after_cap": a.target,
        "chosen": {"archives": len(chosen), "gb": round(sum(gb[n] for n in chosen), 1), "segments": len(rows),
                   "distinct_labels": len(chosen_labels),
                   "segments_after_cap": sum(min(n, a.max_per_label) for n in chosen_labels.values()),
                   "task_groups": len({task_group(n) for n in chosen}), "names": chosen},
        "per_archive": stats,
    }
    if a.filter_report:
        a.filter_report.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in report.items() if k != "per_archive"} | {"chosen": {k: v for k, v in report["chosen"].items() if k != "names"}},
                     indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
