# Results

Every number in [`../README.md`](../README.md) can be recomputed from the files here, on a CPU.
All runs: WGO-Bench revision `1c86a62e5302`, prompt `egoant_raw`, judge `Qwen/Qwen3-32B-AWQ`.

| Folder | Models |
|---|---|
| [`zeroshot-v1/`](zeroshot-v1/run.md) | Qwen3.6-27B, Qwen3.8-27B (AWQ INT4), Qwen3-VL-8B-Instruct; judge agreement with Gemini |
| [`zeroshot-small/`](zeroshot-small/run.md) | Qwen3-VL-2B-Instruct, Qwen3-VL-4B-Instruct |
| [`zeroshot-flora/`](zeroshot-flora/run.md) | FLORA captioner |

Inside each folder:

| File | Content | Written by |
|---|---|---|
| `run.md` | setup, model revisions, throughput, scores | — |
| `preds*.jsonl` | one row per segment: raw reply and parsed label | [`label.py`](../label.py) |
| `judged*.jsonl` | the judge's verdict per segment | [`judge.py`](../judge.py) |
| `score*.json` | accuracy and 95% intervals (`_all`: full set, `_homer`: HomER only) | [`score.py`](../score.py) |
| `compare*.json` | paired comparison of two models | [`compare.py`](../compare.py) |
| `slurm/` | batch scripts of the run, cluster names replaced by placeholders | — |

Two more files sit at this level:

- [`per_subset_ci.py`](per_subset_ci.py) → [`per_subset_ci.json`](per_subset_ci.json): accuracy and interval for each subset, from the committed verdicts.
- [`wgo_robointer_episodes.json`](wgo_robointer_episodes.json): the 26 RoboInter-Data (DROID) episodes behind the `robointer_droid` subset. Anyone training on RoboInter-Data should exclude them. Written by [`wgo_robointer_episodes.py`](../wgo_robointer_episodes.py).
