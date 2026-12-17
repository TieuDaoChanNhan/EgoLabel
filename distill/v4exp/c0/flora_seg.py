"""Segment every WGO episode with FLORA-TempSeg only (no captioner). Writes one JSON row per episode."""
import json, os, sys, traceback
from pathlib import Path
C = Path.home() / "c0"
sys.path.insert(0, str(C / "Flora" / "tempseg"))
from batch_utils import pipeline, api  # noqa: E402
from batch_utils.config import PROFILE_POOLS  # noqa: E402
from batch_utils.models import Session  # noqa: E402

eps = {}
for line in open(C / "wgo" / "segments.jsonl"):
    r = json.loads(line)
    eps[r["episode_id"]] = (r["video"], r["subset"])
out = C / "flora_segments.jsonl"
done = {json.loads(l)["episode_id"] for l in open(out)} if out.exists() else set()
session = Session()
load = session.load
cache = {}
def load_once(kind):  # the released pipeline reloads the model for every video
    if kind not in cache:
        cache[kind] = load(kind)
    return cache[kind]
session.load = load_once
for i, (ep, (video, subset)) in enumerate(sorted(eps.items())):
    if ep in done:
        continue
    profile = "human" if subset == "homer" else "yam"
    try:
        videos, canonical = api.DataEnginePipeline._inputs(str(C / "wgo" / video), profile, None, None, False, "")
        segs, _ = pipeline.segment(videos, PROFILE_POOLS[canonical], session, "", lambda *a, **k: None)
        row = {"episode_id": ep, "segments": [{"start_sec": s["start_s"], "end_sec": s["end_s"], "label": ""} for s in segs]}
    except Exception:
        traceback.print_exc()
        row = {"episode_id": ep, "segments": [], "failed": True}
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(f"SEG|{i + 1}/{len(eps)}|{ep}|{len(row['segments'])} segments", flush=True)
