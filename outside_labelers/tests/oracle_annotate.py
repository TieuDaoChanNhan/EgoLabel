"""Run the real lerobot-annotate CLI with one addition, for the oracle test (tests/run_oracle.sh).

Every describe / segment prompt gets a marker naming the WGO episode and the time window that
prompt covers: [[ORACLE {"episode_id": ..., "w0": ..., "w1": ...}]]. tests/fake_vlm_server.py
--gold answers the segment prompt with the gold segments of that window. Nothing else changes:
frame decoding, contact sheets, the HTTP client, span cleaning, windowing, stitching and the
parquet writer are all lerobot's own code.

    python tests/oracle_annotate.py <dataset dir> --root=<dataset dir> <lerobot-annotate flags...>
"""

import json
import sys
from pathlib import Path

from lerobot.annotations.steerable_pipeline.modules import plan_subtasks_memory as psm

ds = Path(sys.argv[1])
ep_ids = {e["episode_index"]: e["episode_id"] for e in json.loads((ds / "episode_map.json").read_text())["episodes"]}
_orig = psm.PlanSubtasksMemoryModule._video_message


def _marked(self, record, prompt, window=None):
    msgs = _orig(self, record, prompt, window=window)
    ts = record.frame_timestamps
    w0, w1 = (float(window[0]), float(window[1])) if window is not None else (float(ts[0]), float(ts[-1]))
    mark = json.dumps({"episode_id": ep_ids[record.episode_index], "w0": w0, "w1": w1,
                       "images": sum(p.get("type") in ("image", "image_url") for p in msgs[0]["content"])})
    msgs[0]["content"][-1]["text"] += f"\n[[ORACLE {mark}]]"
    return msgs


psm.PlanSubtasksMemoryModule._video_message = _marked

from lerobot.scripts.lerobot_annotate import main  # noqa: E402

sys.argv = ["lerobot-annotate", *sys.argv[2:]]
main()
