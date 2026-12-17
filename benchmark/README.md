# WGO-Bench subtask labeling: evaluation harness

This folder evaluates video captioners that label manipulation subtasks. It runs the subtask labeling task of [WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench) with gold segment boundaries, scores the labels with an open-weight judge model, and compares labelers with paired statistics. Every model runs behind an OpenAI-compatible endpoint (vLLM), so any vision-language model can be evaluated without changing the code.

## Contents

1. [Task](#task)
2. [Protocol](#protocol)
3. [Judge](#judge)
4. [Results](#results)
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
| Dataset | [`macrodata/WGO-Bench`](https://huggingface.co/datasets/macrodata/WGO-Bench), revision `1c86a62e5302` (pinned; earlier revisions carry older HomER annotations) |
| Evaluation set | the full labeling set: 100 episodes, 743 segments in three subsets (below) |
| Frames | 5 per segment, sampled evenly from the first to the last frame of the segment, longest side 640 px, JPEG quality 85 |
| Labeler prompt | `egoant_raw` (see [`label.py`](label.py)); asks for one imperative phrase with the main object and the destination when visible, returned as JSON |
| Decoding | temperature 0, at most 256 new tokens, thinking disabled for models that support it |
| Judge | text only: gold label, predicted label and episode instruction; never the video |
| Failed outputs | an empty reply or no decodable frames counts as no match; replies that are not valid JSON are kept (first line) and counted separately |
| Use of the data | evaluation only; no training, prompt tuning or model selection on WGO-Bench; models are chosen on a [separate validation set](#choosing-a-model-on-the-validation-set) |

**Subsets.**

| Subset | Source | Video | Episodes | Segments |
|---|---|---|---|---|
| `homer` | HomER | egocentric human video, household tasks | 25 | 470 |
| `robointer_droid` | RoboInter-Data (DROID) | single-arm robot, tabletop tasks | 50 | 150 |
| `galaxea` | RoboCOIN (Galaxea robot) | robot, tabletop arrangement tasks | 25 | 123 |

**Metrics.**

- **Pooled accuracy:** matched segments / gold segments. This is how the Macrodata write-up reports labeling accuracy.
- **Subset average:** the mean of the three per-subset accuracies, so each source counts equally. This is how the Flora paper reports it, and it is the **main metric** of this harness: pooled accuracy is dominated by HomER (470 of 743 segments).
- **Per subset:** accuracy on each subset is always reported next to the two full-set numbers.
- **95% intervals** come from an episode-level bootstrap (2,000 draws, resampling episodes within each subset). Segments of one episode are correlated, so resampling segments would understate the uncertainty.
- **Comparisons** between two labelers use a paired bootstrap: each draw scores both labelers on the same resampled episodes. A difference is called clear only when its 95% interval excludes zero.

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

Agreement is 89.9% and Cohen's kappa 0.76. Every disagreement goes the same way: the open judge rejects 8 of the 60 labels Gemini accepts and never accepts a label Gemini rejects. Scores from this harness are therefore stricter than Gemini-judged scores and should not be compared with them directly. Qwen3.6-27B, which EgoANT reports at 55.7% on HomER with Gemini, scores 47.7% here with the same prompt and frames, a shift consistent with the agreement table. With 79 pairs, the agreement estimate itself is uncertain by several points.

## Results

Zero-shot, open judge, revision `1c86a62e5302`, all 743 segments labeled with 0 failed replies. Accuracy in %, 95% episode-bootstrap intervals in brackets. The 27B models come first, then the Qwen3-VL family by size.

| Labeler | Full set, subset avg. (main) | Full set, pooled | Throughput (segments/s, higher is faster) |
|---|---|---|---|
| [Qwen3.6-27B](https://huggingface.co/Qwen/Qwen3.6-27B) | **48.7** [42.2, 55.8] | **48.0** [42.0, 53.9] | 5.1 |
| [Qwen3.8-27B (AWQ INT4)](https://huggingface.co/cyankiwi/Qwen3.8-27B-AWQ-INT4) | 45.6 [39.0, 52.7] | 43.6 [36.9, 49.9] | 5.4 |
| [FLORA captioner (27B)](https://huggingface.co/nvidia/flora-captioner) | 38.4 [32.6, 45.2] | 38.8 [33.8, 44.4] | 0.3 (not comparable, see below) |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 39.7 [33.8, 46.2] | 38.2 [32.7, 43.5] | 9.3 |
| [Qwen3-VL-4B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | 36.7 [30.8, 43.4] | 37.8 [31.8, 44.1] | 16.5 |
| [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) | 33.9 [28.5, 40.0] | 34.3 [29.8, 39.4] | 16.9 |

**Per subset** (accuracy in %, 95% episode-bootstrap interval of that subset alone):

| Labeler | `homer` (470 segments) | `robointer_droid` (150) | `galaxea` (123) |
|---|---|---|---|
| Qwen3.6-27B | **47.7** [40.0, 56.0] | **44.7** [34.6, 55.0] | **53.7** [40.0, 70.4] |
| Qwen3.8-27B (AWQ INT4) | 41.5 [32.5, 50.2] | 43.3 [34.2, 52.7] | 52.0 [36.0, 68.4] |
| FLORA captioner (27B) | 39.8 [33.0, 48.1] | 30.0 [22.7, 36.8] | 45.5 [31.3, 62.8] |
| Qwen3-VL-8B-Instruct | 36.4 [28.9, 43.8] | 42.0 [32.7, 51.8] | 40.7 [28.5, 55.7] |
| Qwen3-VL-4B-Instruct | 39.1 [30.4, 48.2] | 36.7 [27.1, 46.5] | 34.1 [22.9, 50.5] |
| Qwen3-VL-2B-Instruct | 34.9 [29.2, 41.2] | 33.3 [25.0, 43.3] | 33.3 [22.8, 48.9] |

Per-subset intervals are computed from the committed verdicts by [`results/per_subset_ci.py`](results/per_subset_ci.py) ([`per_subset_ci.json`](results/per_subset_ci.json)). `robointer_droid` and `galaxea` are small (50 and 25 episodes), so their intervals are wide: on `galaxea` alone a single labeler is uncertain by about ±15 points, and no difference between two labelers there should be read as real without a paired test.

**Serving.** The Qwen models are served with vLLM 0.34 on one NVIDIA GH200 and return valid JSON on every segment. FLORA cannot be loaded correctly by vLLM, so it runs through [`serve_hf.py`](serve_hf.py), a plain `transformers` server that handles one request at a time; its throughput (about 3.5 s per segment) reflects that server, not the model, and is not comparable with the vLLM rows. Its accuracy is comparable: it gets the same input as every other labeler (5 frames and the `egoant_raw` prompt), not its native input format, and its plain-text replies are read from the first line.

Paired comparisons between labelers, per-segment predictions, verdicts and run details are in [`results/zeroshot-v1/`](results/zeroshot-v1/run.md), [`results/zeroshot-small/`](results/zeroshot-small/run.md) and [`results/zeroshot-flora/`](results/zeroshot-flora/run.md).

For context, published numbers on HomER with the Gemini judge: Flora captioner 64.0 and GPT-6 Astra 64.0 (Flora paper, arXiv 2610.31779), Qwen3.6-27B 55.7 and Qwen3.5-397B 50.2 (EgoANT report). These use a different judge (and, for Flora, its native input), so they are not directly comparable with the table above.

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

[`vm/`](vm/) holds the same steps as shell scripts for a single-GPU Ubuntu VM (`setup.sh`, `serve.sh`, `run_zeroshot.sh`). On a Slurm cluster, download weights, data and packages on a node with internet access and set `HF_HUB_OFFLINE=1` in the job; the servers listen on `127.0.0.1`, so compute nodes need no outside network.

## Evaluating another model

To score your own model (for example a fine-tuned checkpoint), you do not need to change any code:

1. Serve it behind an OpenAI-compatible endpoint, for example `vllm serve <your-model> --port 8000`. A LoRA adapter can be served with vLLM's `--enable-lora --lora-modules name=<path>` and called by that name.
2. Run steps 2 to 4 above with `--model <your-model>` and a new `--out` directory.
3. Compare it with the reference runs in [`results/`](results/) using `benchmark.compare`.

Keep the prompt (`egoant_raw`), the frame settings, the judge and the dataset revision unchanged: they define the benchmark, and changing any of them makes the numbers incomparable with the table above. A different prompt can be added to `PROMPTS` in [`label.py`](label.py) under a new name; report results with it as a separate setting.

If vLLM cannot load the model correctly (wrong weight dtypes, or a checkpoint format it rejects), [`serve_hf.py`](serve_hf.py) serves it with `transformers` instead and exposes the two endpoints [`label.py`](label.py) needs. It handles one request at a time, so run [`label.py`](label.py) against it with `--workers 1`. It was written for `nvidia/flora-captioner`; [`results/zeroshot-flora/run.md`](results/zeroshot-flora/run.md) explains why vLLM did not work there.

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

| File | Role |
|---|---|
| [`wgo_prepare.py`](wgo_prepare.py) | download the pinned dataset; write one mp4 per episode and one JSONL row per gold segment |
| [`wgo_robointer_episodes.py`](wgo_robointer_episodes.py) | identify the RoboInter-Data (DROID) episodes behind `robointer_droid`, for exclusion from training data |
| [`label.py`](label.py) | sample frames, call the labeler, parse `{"label": ...}`; the gold label is removed before the model call |
| [`judge.py`](judge.py) | judge predicted against gold labels with the rubric; cached verdicts |
| [`score.py`](score.py) | pooled and subset-average accuracy with episode-bootstrap intervals |
| [`compare.py`](compare.py) | paired bootstrap comparison of two labelers |
| [`judge_agreement.py`](judge_agreement.py) | agreement of the judge with the released Gemini verdicts |
| [`serve_hf.py`](serve_hf.py) | OpenAI-compatible server over `transformers`, for a model vLLM cannot load correctly |
| [`common.py`](common.py) | JSONL helpers, the chat call, reply parsing |
| [`tests/`](tests/) | unit tests (no GPU, network or video needed) |
| [`vm/`](vm/) | scripts for a single-GPU VM |
| [`results/`](results/) | committed predictions, verdicts and scores of reported runs |

## Limitations

- **Judge.** Scores depend on the judge. The open judge is stricter than the reference Gemini judge; agreement is measured on 79 pairs only. No human evaluation of the judge has been done yet.
- **Benchmark size.** The full set has 743 segments from 100 episodes, so 95% intervals on the main metric are about ±6 to ±7 points for a single labeler; differences of a few points are not distinguishable. `robointer_droid` (150 segments) and `galaxea` (123 segments) are much smaller, so per-subset numbers are indicative only.
- **Domain.** The three subsets cover household human video and tabletop robot manipulation. Results may not carry over to other settings such as workshops or factories.
- **Fixed inputs.** Five frames per segment without neighbouring context. Longer segments may lose detail; other input choices are possible but are separate settings.

## Sources and licenses

- WGO-Bench data: [macrodata/WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench), CC-BY-NC-SA-4.0. Protocol and judge rubric: [Macrodata, *Segmenting Robot Video into Actionable Subtasks*](https://macrodata.co/blog/annotating-robot-video-subtasks).
- Data preparation, the `egoant_raw` prompt and the transcribed rubric are adapted from [EgoANT](https://github.com/ShuaiZhou302/EgoANT), MIT license; the exact version used is listed in [`THIRD_PARTY.md`](THIRD_PARTY.md).
- Reference numbers: Flora paper (arXiv 2610.31779) and the EgoANT report.
