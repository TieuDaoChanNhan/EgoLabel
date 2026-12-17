# Outside labelers on WGO-Bench: Flora (native input) and lerobot-annotate

Puts two outside labelers next to our fine-tuned labeler on the same 743 WGO-Bench gold segments,
with the same judge and statistics as `benchmark/`. Results and findings:
[`benchmark/results/outside-labelers/run.md`](../benchmark/results/outside-labelers/run.md).

| Run | What it tests | Script |
|---|---|---|
| lerobot-annotate | Hugging Face's pipeline (lerobot 0.7.0): whole episode in, its own cuts + labels out, matched to gold segments by time overlap | `gpu_1_annotate.sh` |
| Same VLM per gold segment | Qwen3.6-27B with the benchmark protocol on the same server, so lerobot-annotate vs this = pipeline effect only; vs `zeroshot-v1` = setup check | `gpu_1_annotate.sh` |
| Flora, native input | Flora as NVIDIA built it: BEFORE/TARGET/AFTER, 8 Hz, <=64 frames, its own prompt (`benchmark/results/zeroshot-flora` gave it 5 frames + `egoant_raw`) | `gpu_2_flora.sh` |

## Setup

```bash
cd outside_labelers
cat > local.env <<'EOF'            # optional, git-ignored: where data, runs and models go
EXT=${EXT:-/big/disk/outside_labelers}
EOF
bash setup.sh                      # .venv (lerobot, Flora, scoring) + .venv-srv (vLLM 0.33)
source common.sh
(cd "$EGO" && "$PY" -m benchmark.wgo_prepare --root "$WGO")   # WGO-Bench @1c86a62e5302
"$PY" wgo_to_lerobot.py --root "$WGO" --out "$LR"            # LeRobot v3.0 copies, ~20 min CPU
```

Disk under `$EXT`: WGO-Bench + LeRobot copies 2.1 GB, Qwen3.6-27B 56 GB, judge 19 GB, Flora 109 GB;
environments ~18 GB.

## Run order

```bash
GPU=0 SMOKE=1 bash gpu_1_annotate.sh                                # ~15 min check
GPU=0 setsid nohup bash gpu_1_annotate.sh > $LOGS/gpu_1.log 2>&1 &  # >= 70 GB GPU
GPU=1 SMOKE=1 bash gpu_2_flora.sh full
GPU=1 setsid nohup bash gpu_2_flora.sh full > $LOGS/gpu_2.log 2>&1 & # >= 75 GB GPU
GPU=0 bash gpu_3_judge.sh                                           # after both: judge + $RUNS/REPORT.md
```

All results are full precision, as in the reference runs. The 4-bit options in the scripts
(`LABELER=awq`, `gpu_2_flora.sh convert|4bit`) are for pipeline checks on small GPUs only: their
numbers are not comparable with the references and are not reported. On a GPU shared with other
jobs, a step refuses to start and prints a `GPU_UTIL` that fits. Each step stops only its own server.

## Files

| File | Role |
|---|---|
| `common.sh` | paths, labeler choice, `serve` / `stop_serve`, `fetch`, GPU check, lerobot-annotate flags |
| `setup.sh`, `env/*.freeze.txt` | the two environments, exact versions |
| `wgo_to_lerobot.py` | WGO mp4 -> LeRobot v3.0 datasets with real video (one per subset x resolution, 10 fps, episode task) |
| `lerobot_readback.py` | annotated datasets -> subtask spans -> best-overlap match per gold segment -> `preds.jsonl` + IoU / boundary F1 |
| `label_av1.py` | `benchmark.label` + a PyAV reader for the AV1 Galaxea videos |
| `flora_native.py` | Flora via NVIDIA's `batch_utils`, gold segments as targets; `--plan-only` (CPU), `--mode full` (`--mode 4bit`: checks only) |
| `flora_to_nf4.py` | 4-bit copy of Flora for pipeline checks on a 24 GB GPU (not comparable) |
| `report.py` | `benchmark.score` / `benchmark.compare` over all runs -> `$RUNS/REPORT.md` |
| `tests/run_oracle.sh` | CPU end-to-end test: lerobot-annotate with a stand-in VLM that answers the gold segments (`fake_vlm_server.py`, `oracle_annotate.py`) |

## Settings and why

- **Same information for everyone:** every labeler gets the episode task text (Flora: its optional
  episode instruction; lerobot-annotate: `derive_task_from_video=off`).
- **lerobot-annotate:** tool defaults except subtasks only (no plan, memory, rephrasings,
  interjections or VQA), temperature 0, thinking off, `plan_max_steps=24`. That setting is a line in
  its segment prompt (one prompt per 30 s window; the code does not truncate); the default 8 would
  ask for coarser cuts than HomER's gold, which has up to 23 segments starting in one window.
- **Its VLM:** Qwen3.6-27B (the strongest zero-shot labeler here, the distillation teacher) with the
  revision and server flags of `zeroshot-v1`, so the per-segment run should reproduce its 48.7.
- **Matching:** each gold segment takes the overlapping subtask with the most overlap; cut quality
  is reported separately. Even with perfect answers the tool cuts at every 30 s window edge, so
  boundary F1 tops out at 0.93 HomER / 0.90 DROID / 0.97 Galaxea.
- **Flora:** NVIDIA's code builds every input; only the targets (gold segments instead of TempSeg)
  and the demo's 120 s limit differ. Human profile for HomER, single-view robot path otherwise.
- **Galaxea videos are AV1,** which common OpenCV builds open but cannot decode; `label_av1.py`
  falls back to PyAV for the same frame indices (resize and JPEG unchanged).
- **Judge:** `Qwen/Qwen3-32B-AWQ` at the benchmark's revision; `gpu_3_judge.sh` first re-judges the
  `zeroshot-v1` Qwen3.6-27B labels and reports agreement with the committed verdicts.

## Verified

- Conversion + lerobot-annotate + read-back (`tests/run_oracle.sh`, CPU): with a stand-in VLM that
  answers the gold segments, all 743 gold labels come back exactly and every request carries images.
- Flora input building on all 743 segments (`--plan-only`): all complete, largest input 8.5k tokens.
- `report.py` reproduces the committed references (ours 50.2, Qwen3.6-27B 48.7, Flora 38.4).
- Full run on a B200 node: see `run.md` (setup check −0.3, judge agreement 742/743).
