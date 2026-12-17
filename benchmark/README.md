# EgoLabel-Bench: subtask labeling evaluation harness

This folder evaluates video captioners that label manipulation subtasks. Given the human cut of each subtask, a labeler names the step from 5 frames; an open-weight judge model scores the label against the human one, and labelers are compared with paired statistics. Every model runs behind an OpenAI-compatible endpoint (vLLM), so any vision-language model can be evaluated without changing the code.

**EgoLabel-Bench** scores each labeler in four cells: two test sets, [WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench) (743 segments) and FineART-100 (1,396 segments from [`lerobot/FineART`](https://huggingface.co/datasets/lerobot/FineART)), each with and without the episode task given to the labeler. The **EgoLabel-Bench score** is the mean of the four cells. The design is in [`PROTOCOL.md`](PROTOCOL.md); the sections below describe the task, judge and tools.

## Results

Label accuracy in %, 95% interval in brackets (WGO-Bench: subset average, episode bootstrap; FineART-100: all segments, task bootstrap). The EgoLabel-Bench score is the unweighted mean of the four cells, with a joint bootstrap interval. Full results, paired comparisons and run details: [`results/egolabel-bench/RESULTS.md`](results/egolabel-bench/RESULTS.md).

| Labeler | EgoLabel-Bench score | WGO-Bench, task | WGO-Bench, no task | FineART-100, task | FineART-100, no task |
|---|---|---|---|---|---|
| Qwen3.6-27B (teacher) | **34.7** [29.2, 40.5] | 48.7 [42.2, 55.8] | **37.0** [30.7, 43.6] | **31.0** [20.7, 43.3] | 22.1 [14.6, 29.5] |
| Ours: distill-v2 selected model (4B; not the final model) | 32.9 [28.0, 38.2] | **50.1** [44.4, 56.1] | 28.9 [23.2, 35.2] | 30.5 [20.3, 42.3] | **22.2** [15.4, 28.8] |
| Qwen3-VL-8B-Instruct | 25.1 [20.7, 30.3] | 39.7 [33.8, 46.2] | 26.1 [20.9, 31.9] | 18.6 [10.6, 28.4] | 16.2 [9.3, 23.7] |
| Qwen3-VL-4B-Instruct (our base) | 19.1 [16.1, 22.3] | 36.7 [30.8, 43.4] | 26.3 [21.4, 31.3] | 9.4 [4.1, 15.4] | 3.9 [2.1, 6.0] |
| FLORA captioner, 5 frames | 18.5 [15.6, 21.9] | 38.4 [32.6, 45.2] | 26.4 [21.7, 32.1] | 5.1 [2.0, 8.8] | 4.2 [1.9, 7.3] |

Our labeler is 1.8 points below its 27B teacher on the score (paired interval −4.9 to +1.0, not a clear difference) and clearly above the other three labelers.

The judge agrees with a person on both test sets: Cohen's kappa 0.67 on WGO-Bench and 0.80 on FineART-100, 120 blind pairs, one rater ([`results/egolabel-bench/RESULTS.md`](results/egolabel-bench/RESULTS.md#judge-check)).

## Contents

1. [Results](#results)
2. [Task](#task)
3. [Protocol](#protocol)
4. [Judge](#judge)
5. [Running the benchmark](#running-the-benchmark)
6. [Evaluating another model](#evaluating-another-model)
7. [Choosing a model on the validation set](#choosing-a-model-on-the-validation-set)
8. [Code layout](#code-layout)
9. [Limitations](#limitations)
10. [Sources and licenses](#sources-and-licenses)

## Task

An episode is a manipulation video with a high-level instruction and a list of gold subtask segments. For each segment, the labeler sees frames from that segment only, together with the episode instruction, and writes one short imperative phrase describing the completed event.

```
episode instruction : "use pitcher to pour water into tall glass and wine glass"
segment             : 0.0 s – 7.7 s
labeler input       : 5 frames sampled evenly in [0.0, 7.7] + the instruction
labeler output      : {"label": "twist open the pitcher lid"}
gold label          : "twist open the pitcher lid"
judge verdict       : {"match": true}
```

Segment boundaries are given, so the task measures labeling quality alone, independent of temporal segmentation.

## Protocol

| Item | Setting |
|---|---|
| Test sets | WGO-Bench ([`macrodata/WGO-Bench`](https://huggingface.co/datasets/macrodata/WGO-Bench), revision `1c86a62e5302`, pinned; earlier revisions carry older HomER annotations): 100 episodes, 743 segments. FineART-100 (100 episodes of [`lerobot/FineART`](https://huggingface.co/datasets/lerobot/FineART), listed with the revision in [`specs/fineart100_episodes.json`](specs/fineart100_episodes.json)): 1,396 segments |
| Task modes | task given (the episode task in the labeler's prompt) and no task (`not given` in its place); the judge sees the real task in both |
| Frames | 5 per segment, sampled evenly from the first to the last frame of the segment, longest side 640 px, JPEG quality 85 |
| Labeler prompt | `egoant_raw` (see [`label.py`](label.py)); asks for one imperative phrase with the main object and the destination when visible, returned as JSON |
| Decoding | temperature 0, at most 256 new tokens, thinking disabled for models that support it |
| Judge | text only: gold label, predicted label and episode task; never the video |
| Failed outputs | an empty reply or no decodable frames counts as no match; replies that are not valid JSON are kept (first line) and counted separately |
| Use of the data | evaluation only; no training, prompt tuning or model selection on either test set; models are chosen on a [separate validation set](#choosing-a-model-on-the-validation-set) |

**Test sets.**

| Test set | Source | Video | Episodes | Segments |
|---|---|---|---|---|
| WGO-Bench `homer` | HomER | egocentric human video, household tasks | 25 | 470 |
| WGO-Bench `robointer_droid` | RoboInter-Data (DROID) | single-arm robot, tabletop tasks | 50 | 150 |
| WGO-Bench `galaxea` | RoboCOIN (Galaxea robot) | robot, tabletop arrangement tasks | 25 | 123 |
| FineART-100 | FineART (ALOHA, top camera) | bimanual teleoperation, 25 tasks | 100 | 1,396 |

FineART annotates only the start of each subtask, so each segment ends where the next begins; the 100 segments labeled "Return to Home Position" are excluded (no object or place to name). Details in [`PROTOCOL.md`](PROTOCOL.md).

**Metrics.**

- **WGO-Bench:** the mean of the three per-subset accuracies (subset average), so each source counts equally; pooled accuracy would be dominated by HomER (470 of 743 segments). 95% intervals from an episode bootstrap (2,000 draws, resampling episodes within each subset).
- **FineART-100:** matched segments / segments. 95% intervals from a task bootstrap: the episodes of one task are near copies, so the 25 tasks are resampled, each with all its episodes.
- **EgoLabel-Bench score:** the unweighted mean of the four cells, so each test set and each task mode counts equally (weighting by segments would let FineART-100, with 1,396 segments, outweigh WGO-Bench). It is given only for a labeler with all four cells. Its 95% interval comes from a joint bootstrap: each draw resamples WGO-Bench episodes and FineART-100 tasks once and scores all four cells on it.
- Pooled and per-subset accuracies are in each `score.json` as diagnostics.
- **Comparisons** between two labelers use a paired bootstrap: each draw scores both labelers on the same resampled episodes (or tasks). A difference is called clear only when its 95% interval excludes zero. The same holds for the EgoLabel-Bench score, whose paired interval uses the shared draws of all four cells.

## Judge

The reference protocol uses `gemini-3.5-flash` as judge. This harness uses an open-weight model served locally, with the same rubric, so that evaluation needs no API access and no data leaves the machine:

- Model: [`Qwen/Qwen3-32B-AWQ`](https://huggingface.co/Qwen/Qwen3-32B-AWQ), the 4-bit AWQ release published by the Qwen team.
- Settings: temperature 0, thinking disabled, at most 64 output tokens.
- Rubric: the label judge rubric from the Macrodata write-up, unchanged ([`judge.py`](judge.py)). A label matches when the main action, the main object and, where central, the source or destination are right; synonyms and slightly less detail are accepted; vague or hallucinated labels are rejected.

**Agreement with the reference judge.** The EgoANT project released 79 HomER label pairs with `gemini-3.5-flash` verdicts. Re-judged by the open judge:

| | Gemini: match | Gemini: no match |
|---|---|---|
| Open judge: match | 52 | 0 |
| Open judge: no match | 8 | 19 |

Agreement is 89.9% and Cohen's kappa 0.76. Every disagreement goes the same way: the open judge rejects 8 of the 60 labels Gemini accepts and never accepts a label Gemini rejects. Scores from this harness are therefore stricter than Gemini-judged scores and should not be compared with them directly. With 79 pairs, the agreement estimate itself is uncertain by several points. Against a person, on both test sets (120 blind pairs, one rater), the judge agrees on 86.7% of pairs, kappa 0.73, and leans the other way: it accepts a few labels the person rejects ([`results/egolabel-bench/RESULTS.md`](results/egolabel-bench/RESULTS.md#judge-check)).

## Running the benchmark

Requirements: an NVIDIA GPU with enough memory for the labeler (the 8B model needs about 20 GB, the 27B models in bf16 about 60 GB) and the judge (about 20 GB), Python 3.10 or newer, and [vLLM](https://docs.vllm.ai) in its own environment (vLLM 0.34 needs Python 3.11 or newer). On a single 32 GB GPU the labeler and the judge are served one after the other; with more memory or several GPUs they can run side by side.

**1. Environment and data**

```bash
python -m venv .venv && .venv/bin/pip install -r benchmark/requirements.txt
python3.12 -m venv .venv-vllm && .venv-vllm/bin/pip install vllm==0.34.0

.venv/bin/python -m benchmark.wgo_prepare --root data/wgo     # downloads the pinned revision
.venv/bin/python -m pytest -q benchmark/tests                 # unit tests, no GPU needed
```

`data/wgo/manifest.json` should report 100 episodes and 743 segments.

**2. Label**

```bash
.venv-vllm/bin/vllm serve Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8000 \
    --max-model-len 16384 --limit-mm-per-prompt '{"image": 8}' --max-num-seqs 16 &

.venv/bin/python -m benchmark.label --root data/wgo --out runs/qwen3vl8b/preds.jsonl \
    --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct
```

Add `--subset homer` to label HomER only, `--limit 20` for a smoke test. Interrupted runs resume where they stopped, and failed segments are retried; use a new `--out` for each model. A model whose thinking cannot be disabled may run out of its 256 tokens before answering: check that `failed` and `not_json` are 0 in the score file.

**3. Judge**

```bash
.venv-vllm/bin/vllm serve Qwen/Qwen3-32B-AWQ --revision 0499c3ac83fdef8810b907a23894ba91e95eddd8 \
    --host 127.0.0.1 --port 8001 --max-model-len 4096 &

.venv/bin/python -m benchmark.judge --root data/wgo --preds runs/qwen3vl8b/preds.jsonl \
    --out runs/qwen3vl8b/judged.jsonl --base-url http://127.0.0.1:8001/v1 \
    --model Qwen/Qwen3-32B-AWQ --cache runs/judge_cache.jsonl
```

Verdicts are cached by judge model and prompt, so judging the same pair twice costs nothing.

**4. Score and compare**

Without `--subset`, `score` reports pooled accuracy, the subset average and each subset's accuracy over the full set; `--subset homer` (or another subset name) scores one subset alone, with its own interval. `compare` reports the paired difference on both pooled accuracy and the subset average.

```bash
.venv/bin/python -m benchmark.score --root data/wgo \
    --judged runs/qwen3vl8b/judged.jsonl --preds runs/qwen3vl8b/preds.jsonl --out runs/qwen3vl8b/score_all.json

.venv/bin/python -m benchmark.compare --root data/wgo \
    --a runs/qwen36-27b/judged.jsonl --b runs/qwen3vl8b/judged.jsonl --out runs/compare_qwen36-27b_vs_qwen3vl8b.json
```

**5. Judge agreement (optional)**

```bash
git clone https://github.com/ShuaiZhou302/EgoANT.git egoant && git -C egoant checkout b27ea59f5f
.venv/bin/python -m benchmark.judge_agreement extract --root data/wgo --out runs/agree/pairs.jsonl \
    --egoant-json egoant/reference_outputs/wgo_homer_v5_1/scores/semantic_e2e_gemini35.json
.venv/bin/python -m benchmark.judge --pairs runs/agree/pairs.jsonl --out runs/agree/judged.jsonl \
    --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ --cache runs/judge_cache.jsonl
.venv/bin/python -m benchmark.judge_agreement report --pairs runs/agree/pairs.jsonl --judged runs/agree/judged.jsonl
```

**6. FineART-100, no-task mode and the four-cell table**

```bash
.venv/bin/python -m benchmark.fineart_prepare --root data/fineart100   # 100 episodes, 1,396 segments
.venv/bin/python -m benchmark.label --root data/fineart100 --out runs/fineart100/notask/<name>/preds.jsonl \
    --task-mode none --base-url http://127.0.0.1:8000/v1 --model <model>
# judge as in step 3, then score and compare with tasks as the bootstrap unit:
.venv/bin/python -m benchmark.score --root data/fineart100 --cluster task \
    --judged runs/fineart100/notask/<name>/judged.jsonl --preds runs/fineart100/notask/<name>/preds.jsonl \
    --out runs/fineart100/notask/<name>/score.json
.venv/bin/python -m benchmark.report --runs runs \
    --wgo-root data/wgo --fineart-root data/fineart100 --ref <name>   # score with interval, paired differences
```

`--task-mode none` replaces the episode task in the labeler's prompt with `not given`; the judge still sees the real task. On a VM, `LABELER=<model> NAME=<name> TESTSET=wgo|fineart100 MODE=task|notask bash benchmark/vm/run_eval.sh` runs label, judge and score for one cell and resumes where it stopped.

[`vm/`](vm/) holds the same steps as shell scripts for a single-GPU Ubuntu VM (`setup.sh`, `serve.sh`, `run_eval.sh`, and `run_zeroshot.sh` for the validation set). On a Slurm cluster, download weights, data and packages on a node with internet access and set `HF_HUB_OFFLINE=1` in the job; the servers listen on `127.0.0.1`, so compute nodes need no outside network.

## Evaluating another model

To score your own model (for example a fine-tuned checkpoint), you do not need to change any code:

1. Serve it behind an OpenAI-compatible endpoint, for example `vllm serve <your-model> --port 8000`. A LoRA adapter can be served with vLLM's `--enable-lora --lora-modules name=<path>` and called by that name.
2. Run steps 2 to 4 above with `--model <your-model>` and a new `--out` directory.
3. Compare it with the reference runs in [`results/`](results/) using `benchmark.compare`.

Keep the prompt (`egoant_raw`), the frame settings, the judge and the dataset revision unchanged: they define the benchmark, and changing any of them makes the numbers incomparable with the table above. A different prompt can be added to `PROMPTS` in [`label.py`](label.py) under a new name; report results with it as a separate setting.

If vLLM cannot load the model correctly (wrong weight dtypes, or a checkpoint format it rejects), [`serve_hf.py`](serve_hf.py) serves it with `transformers` instead and exposes the two endpoints [`label.py`](label.py) needs. It handles one request at a time, so run [`label.py`](label.py) against it with `--workers 1`; `--device-map auto` spreads a model that does not fit one GPU over all visible GPUs. It was written for `nvidia/flora-captioner`; [`results/zeroshot-flora/run.md`](results/zeroshot-flora/run.md) explains why vLLM did not work there.

[`flora_native.py`](flora_native.py) runs FLORA with its own input instead (NVIDIA's pipeline: up to 64 frames with context before and after the segment, its own prompt). It writes the same `preds.jsonl` format, so `judge`, `score` and `compare` apply unchanged, but its numbers are a reference with a different input, not a row of the protocol.

## Choosing a model on the validation set

To choose between models, for example the teacher that writes training labels, use the validation set, not WGO-Bench: a student trained on the teacher's labels is tested on WGO-Bench later, so its score would no longer be independent of that choice.

The validation set has 1,600 segments from the sources of the training data, with the 5 frames of each segment already extracted (same sampling and size as above):

| Subset | Source | Segments | Episodes |
|---|---|---|---|
| `hdepic` | HD-EPIC, egocentric human video | 1,000 | 12 |
| `robointer` | RoboInter-Data (DROID), single-arm robot | 300 | 98 |
| `galaxea` | Galaxea Open-World, two-arm robot | 300 | 275 |

It is the public dataset [`TieuDaoChanNhan/egolabel-val`](https://huggingface.co/datasets/TieuDaoChanNhan/egolabel-val) on Hugging Face, for non-commercial use (see its license note).

```bash
hf download TieuDaoChanNhan/egolabel-val --repo-type dataset --local-dir data/val
mkdir -p data/val/frames && tar -xf data/val/frames.tar -C data/val/frames

.venv/bin/python -m benchmark.label --root data/val --frames-root data/val/frames \
    --out runs/val-<name>/preds.jsonl --base-url http://127.0.0.1:8000/v1 --model <model>
.venv/bin/python -m benchmark.judge --root data/val --preds runs/val-<name>/preds.jsonl \
    --out runs/val-<name>/judged.jsonl --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ
.venv/bin/python -m benchmark.score --root data/val --judged runs/val-<name>/judged.jsonl \
    --preds runs/val-<name>/preds.jsonl --out runs/val-<name>/score_all.json
.venv/bin/python -m benchmark.compare --root data/val --a runs/val-<A>/judged.jsonl --b runs/val-<B>/judged.jsonl
```

On a VM: `ROOT=$W/data/val FRAMES=$W/data/val/frames LABELER=<model> NAME=val-<name> bash benchmark/vm/run_zeroshot.sh`, with `GPUS=2` for a model that does not fit on one GPU.

Rule, fixed before any model is scored:

1. Every candidate is run with the settings above. Record the exact model revision and precision, and choose the version (for example the 4-bit one) that will write the labels.
2. The highest subset average wins. If the paired interval of the top two contains zero, take the faster one, measured on the same GPU with the same server settings.
3. WGO-Bench scores of the candidates may be reported after the choice is made.

Two limits: the gold labels here follow the annotation style of each source, which differs from WGO-Bench, so compare models on this set only and never with WGO-Bench numbers; and `hdepic` comes from 12 videos, so its interval is wide. The set also measures labeling from frames, while a teacher that cleans labels sees the original label too; check a sample of its rewritten labels by hand before using them.

## Code layout

```
benchmark/
├── README.md                     this page
├── PROTOCOL.md                   the EgoLabel-Bench design (cells, test sets, statistics, labelers)
├── THIRD_PARTY.md                code, data and models from others, with versions and licenses
├── requirements.txt              packages of the harness environment (vLLM has its own)
├── __init__.py
│
├── wgo_prepare.py                ┐ 1. prepare a test set
├── fineart_prepare.py            ┘
├── label.py                        2. label every segment
├── judge.py                        3. judge every label
├── score.py                        4. score one run
├── compare.py                      5. compare two runs
├── report.py                       6. the EgoLabel-Bench score and table
│
├── common.py                     shared helpers
├── serve_hf.py                   transformers server for models vLLM cannot load
├── flora_native.py               FLORA with its own input (reference only)
├── judge_agreement.py            judge vs Gemini verdicts
├── judge_check.py                judge vs a person
├── wgo_robointer_episodes.py     WGO-Bench episodes to keep out of training data
│
├── specs/
│   ├── fineart100_episodes.json
│   └── wgo_robointer_episodes.json
├── tests/
│   ├── test_harness.py
│   ├── test_serve_hf.py
│   ├── test_flora_native.py
│   └── test_wgo_robointer_episodes.py
├── vm/
│   ├── setup.sh
│   ├── serve.sh
│   ├── run_eval.sh
│   └── run_zeroshot.sh
└── results/
    ├── README.md
    ├── egolabel-bench/            ← the benchmark results
    │   ├── RESULTS.md
    │   ├── score.json             EgoLabel-Bench score per labeler, paired differences
    │   ├── wgo/{task,notask}/<labeler>/{preds.jsonl, judged.jsonl, score.json}
    │   ├── fineart100/{task,notask}/<labeler>/{preds.jsonl, judged.jsonl, score.json}
    │   ├── compare/
    │   ├── fineart_clip_check/
    │   ├── judge_check/
    │   ├── gce/
    │   └── slurm/
    ├── zeroshot-v1/               earlier runs, WGO-Bench with the task given only
    ├── zeroshot-small/            (kept as run records)
    ├── zeroshot-flora/
    ├── per_subset_ci.py
    └── per_subset_ci.json
```

**Pipeline**, in the order a run uses it. Every step reads and writes plain files, resumes where it stopped, and runs on a CPU except the model calls.

| File | Input → output | What it does |
|---|---|---|
| [`wgo_prepare.py`](wgo_prepare.py) | WGO-Bench on Hugging Face → `<root>/videos/`, `segments.jsonl`, `manifest.json` | downloads the pinned revision; one mp4 per episode; one row per gold segment (`segment_id`, `episode_id`, `subset`, `video`, `start_sec`, `end_sec`, `task`, `label`) |
| [`fineart_prepare.py`](fineart_prepare.py) | `lerobot/FineART` + [`specs/fineart100_episodes.json`](specs/fineart100_episodes.json) → the same layout | downloads only the files of the 100 episodes; cuts one top-camera (`cam_high`) clip per episode from the shared LeRobot videos; makes contiguous segments from the subtask start times; drops the excluded labels |
| [`label.py`](label.py) | `segments.jsonl` + a labeler endpoint → `preds.jsonl` | samples 5 frames per segment, removes the gold label, sends frames + `egoant_raw` prompt (+ the task, or `not given` with `--task-mode none`), parses `{"label": ...}`; retries failures; parallel requests (`--workers`) |
| [`judge.py`](judge.py) | `preds.jsonl` + `segments.jsonl` + the judge endpoint → `judged.jsonl` | asks the judge whether the predicted label matches the gold one under the Macrodata rubric (text only); caches verdicts by judge, prompt and label pair |
| [`score.py`](score.py) | `judged.jsonl` (+ `preds.jsonl`) → `score.json` | accuracy (pooled, subset average, per subset) with bootstrap intervals; `--cluster episode` for WGO-Bench, `--cluster task` for FineART-100; counts unjudged, failed and non-JSON replies |
| [`compare.py`](compare.py) | two `judged.jsonl` → `compare.json` | paired bootstrap of the difference between two labelers on the same resampled episodes or tasks; segments only one of them gets right |
| [`report.py`](report.py) | `results/egolabel-bench/*/*/*/score.json` (+ `judged.jsonl` and both `segments.jsonl` for intervals) → Markdown table, `score.json` | one row per labeler: the EgoLabel-Bench score (mean of the four cells, joint bootstrap interval, paired differences against `--ref`) and the four cells |

**Support code**

| File | What it does |
|---|---|
| [`common.py`](common.py) | JSONL read/append/write, the OpenAI-compatible chat call with retries, reply parsing (JSON label or first line) |
| [`serve_hf.py`](serve_hf.py) | a small OpenAI-compatible server over `transformers`, one request at a time, for a model vLLM cannot load correctly (written for `nvidia/flora-captioner`: keeps its Gated DeltaNet parameters in FP32, stops at the end of the first line, `--device-map auto` for several GPUs) |
| [`flora_native.py`](flora_native.py) | runs FLORA through NVIDIA's own pipeline (up to 64 frames with context, its own prompt) on the gold segments, and writes the same `preds.jsonl` format; a reference with a different input, not part of the protocol |
| [`judge_agreement.py`](judge_agreement.py) | extracts the HomER label pairs with Gemini verdicts released by EgoANT, and reports the open judge's agreement and kappa with them |
| [`judge_check.py`](judge_check.py) | draws the blinded judge-versus-person sheet (60 pairs per test set, half accepted and half rejected by the judge), and computes kappa per test set from a filled-in sheet |
| [`wgo_robointer_episodes.py`](wgo_robointer_episodes.py) | finds the RoboInter-Data (DROID) episodes behind the WGO-Bench `robointer_droid` subset, so training data can exclude them |

**Folders**

| Folder / file | Content |
|---|---|
| [`specs/fineart100_episodes.json`](specs/fineart100_episodes.json) | FineART-100 definition: dataset, revision, camera, the 100 episode indices, the excluded labels and why |
| [`specs/wgo_robointer_episodes.json`](specs/wgo_robointer_episodes.json) | the 26 RoboInter-Data episodes behind `robointer_droid` |
| [`tests/test_harness.py`](tests/test_harness.py) | reply parsing, frame sampling and decoding, removal of the gold label, task modes, resume, FineART segments and episode list, judge prompt and cache, scoring and both bootstraps, comparison, Gemini agreement, judge check, report |
| [`tests/test_serve_hf.py`](tests/test_serve_hf.py) | image decoding, token limits, end-of-sequence ids and the stop-at-first-line rule of `serve_hf.py` |
| [`tests/test_flora_native.py`](tests/test_flora_native.py) | profile choice, episode order, resume and target clamping of `flora_native.py` |
| [`tests/test_wgo_robointer_episodes.py`](tests/test_wgo_robointer_episodes.py) | episode-id matching and the exclusion list of `wgo_robointer_episodes.py` |
| [`vm/setup.sh`](vm/setup.sh) | one-time setup of an Ubuntu GPU VM: two environments (harness, vLLM), judge weights, WGO-Bench |
| [`vm/serve.sh`](vm/serve.sh) | starts a vLLM server with the protocol settings and waits until it answers; `stop` stops it |
| [`vm/run_eval.sh`](vm/run_eval.sh) | one EgoLabel-Bench cell: label, judge and score one labeler on one test set in one task mode |
| [`vm/run_zeroshot.sh`](vm/run_zeroshot.sh) | a labeler on the validation set (or WGO-Bench with the task), with the tests and the judge-agreement check |
| [`results/egolabel-bench/RESULTS.md`](results/egolabel-bench/RESULTS.md) | the results: four-cell table, paired comparisons, findings, where each cell was run |
| `results/egolabel-bench/<testset>/<mode>/<labeler>/` | `preds.jsonl` (label per segment), `judged.jsonl` (verdict per segment), `score.json` (accuracy and intervals); `<testset>` is `wgo` or `fineart100`, `<mode>` is `task` or `notask` |
| `results/egolabel-bench/score.json` | the EgoLabel-Bench score of each labeler with its interval, and the paired differences against our labeler (written by `report.py --json-out`) |
| `results/egolabel-bench/compare/` | paired comparisons of our labeler against each other labeler, one file per cell |
| [`results/egolabel-bench/fineart_clip_check/`](results/egolabel-bench/fineart_clip_check/README.md) | 10 FineART clips checked by a person (camera, action, cut) |
| [`results/egolabel-bench/judge_check/`](results/egolabel-bench/judge_check/RATING.md) | the blinded rating sheet (`sheet.csv`), the rating page (`rate.html`), the instructions, the filled-in sheet (`sheet_cuong_tran.csv`) and the agreement report (`report.json`); the judge's verdicts for the sheet (`pairs.jsonl`) are kept out of the repository so the sheet stays blind for further raters |
| `results/egolabel-bench/gce/`, `slurm/` | the scripts behind the runs on 4× A100 and their equivalents for a GH200 cluster |
| `results/zeroshot-*/` | earlier WGO-Bench runs with the task given only (setup, predictions, verdicts, judge agreement); their WGO-Bench task-given cells are copied into `egolabel-bench/` |
| [`results/per_subset_ci.py`](results/per_subset_ci.py) | per-subset intervals of those earlier runs (`per_subset_ci.json`) |

## Limitations

- **Judge.** Scores depend on the judge. The open judge is stricter than the reference Gemini judge; agreement is measured on 79 HomER pairs only. The check against a person on both test sets is pending.
- **Benchmark size.** The full set has 743 segments from 100 episodes, so 95% intervals on the main metric are about ±6 to ±7 points for a single labeler; differences of a few points are not distinguishable. `robointer_droid` (150 segments) and `galaxea` (123 segments) are much smaller, so per-subset numbers are indicative only.
- **Domain.** The three subsets cover household human video and tabletop robot manipulation. Results may not carry over to other settings such as workshops or factories.
- **Fixed inputs.** Five frames per segment without neighbouring context. Longer segments may lose detail; other input choices are possible but are separate settings.
- **FineART-100.** 25 tasks with near-identical episodes, so its intervals are wide (about ±10 points). It tests both recognition and the level of detail a labeler chooses: its labels name whole steps, so a labeler that describes finer motions scores low even when its descriptions are correct. The exclusion of "Return to Home Position" segments was decided after the first runs, on the ground that the step has no object or place to name.
- **Overlap with training data.** Our labelers are trained on data from the same robots as two WGO-Bench subsets: RoboInter-Data (DROID), with the WGO-Bench episodes excluded ([`specs/wgo_robointer_episodes.json`](specs/wgo_robointer_episodes.json)), and Galaxea Open-World. FineART-100 shares no source with their training data.

## Sources and licenses

- FineART data: [lerobot/FineART](https://huggingface.co/datasets/lerobot/FineART), CC-BY-4.0; the revision and episodes are in [`specs/fineart100_episodes.json`](specs/fineart100_episodes.json).
- WGO-Bench data: [macrodata/WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench), CC-BY-NC-SA-4.0. Protocol and judge rubric: [Macrodata, *Segmenting Robot Video into Actionable Subtasks*](https://macrodata.co/blog/annotating-robot-video-subtasks).
- Data preparation, the `egoant_raw` prompt and the transcribed rubric are adapted from [EgoANT](https://github.com/ShuaiZhou302/EgoANT), MIT license; the exact version used is listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).
