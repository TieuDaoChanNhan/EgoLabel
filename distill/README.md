# EgoLabel Distill (v3): a 4B Subtask Labeler for Egocentric and Robot Manipulation Video

This folder distills a hosted frontier model into **Qwen3-VL-4B-Instruct** (LoRA) so that it writes a
one-sentence subtask label for a short segment of manipulation video (5 frames in, `{"label": "..."}` out).
Training uses only public data from three sources: HD-EPIC (egocentric kitchens), RoboInter-Data (DROID,
single-arm robot) and the Galaxea Open-World Dataset (two-arm robot).

The study asks two questions, each answered with a pre-registered rule on a validation set and then checked
once on a separate test set:

1. **Labels.** Does training on labels *cleaned* by a stronger teacher beat training on the datasets' original
   (*human*) labels?
2. **Reinforcement learning.** After SFT, does GRPO (with or without dynamic sampling) beat simply continuing
   SFT on the same data (*control*)?

The full write-up is **[`REPORT.md`](REPORT.md)**; the pre-registered plan, unchanged since before the runs, is
[`PLAN.md`](PLAN.md).

## Main results

**EgoLabel-Bench** (test, used only after every choice was made): four cells, WGO-Bench (743 segments) and
FineART-100 (1,396 segments), each labelled with the episode task given and with `not given`. Score = mean of the
four cells, LLM-judge match accuracy in %.

| Labeler | Size | Score | WGO task | WGO no task | FineART task | FineART no task |
|---|---|---|---|---|---|---|
| `google/gemini-4-neon`, effort medium (teacher, hosted) | — | 60.2 | 72.3 | 62.8 | 57.8 | 48.1 |
| **Final model, cleaned labels (mean of 2 seeds)** | 4B | **35.7** | **53.1** | **39.5** | 27.8 | **22.4** |
| Qwen3.6-27B, zero-shot | 27B | 34.7 | 48.7 | 37.0 | 31.0 | 22.1 |
| distill-v2 selected model | 4B | 32.9 | 50.1 | 28.9 | 30.5 | 22.2 |
| Qwen3.5-4B, zero-shot | 4B | 31.8 | 44.6 | 31.5 | 32.0 | 19.2 |
| Final model, human labels (mean of 2 seeds) | 4B | 29.3 | 45.4 | 30.8 | 22.5 | 18.7 |
| Qwen3-VL-8B-Instruct, zero-shot | 8B | 25.1 | 39.7 | 26.1 | 18.6 | 16.2 |
| Qwen3-VL-4B-Instruct, zero-shot (the base) | 4B | 19.1 | 36.7 | 26.3 | 9.4 | 3.9 |
| FLORA, 5 frames | — | 18.5 | 38.4 | 26.4 | 5.1 | 4.2 |
| InternVL3.5-4B, zero-shot | 4B | 16.6 | 31.4 | 16.4 | 12.9 | 5.9 |
| Gemma-4-E4B, zero-shot | 4B | 10.7 | 24.6 | 12.3 | 4.7 | 1.1 |

Paired differences, final cleaned model minus each row (95% bootstrap interval; *clear* = interval excludes 0):

| Against | Difference | Clear? |
|---|---|---|
| Final model, human labels | **+6.34 [+3.75, +8.60]**, positive in all four cells | yes |
| Qwen3-VL-4B base | +16.62 [+12.55, +19.95] | yes |
| Qwen3-VL-8B | +10.55 [+6.28, +14.13] | yes |
| Qwen3.5-4B | +3.83 [−1.41, +8.66] | no |
| Qwen3.6-27B | +0.99 [−3.30, +5.09] | no |
| Teacher | −24.56 [−28.50, −20.76] | yes (below) |

- **Cleaned labels beat human labels** once GRPO is applied (+6.3 on the test, all four cells). After SFT alone
  the difference is not clear (+1.4 [−0.4, +3.1]).
- **GRPO beats the control** in both arms, on val (+7.0 human, +6.3 cleaned) and on the test (+6.2, +10.2).
  Dynamic sampling makes no difference.
- The final 4B model is **on par with Qwen3.6-27B** and clearly above every other model of its size except
  Qwen3.5-4B (not clear). It remains far below its teacher.
- Labeling speed on one RTX 5090 (vLLM 0.34.0, 743 segments): **7.06 segments/s**, against 6.58 for
  Qwen3.5-4B ([`v3/results/speed/`](v3/results/speed/)).

A zero-shot screen of candidate students on val (REPORT Section 9) selected **Qwen3.5-4B** (val 29.06, against
25.68 for Qwen3-VL-4B) for a rerun of the recipe.

Details, the validation results behind every choice, and the limitations are in [`REPORT.md`](REPORT.md).

## Reproducing the numbers

Every number in this README and in `REPORT.md` is recomputed from the judge verdicts by one script, on a CPU in
about two minutes. The verdicts (352 files) are committed in
[`v3/results/verdicts.tar.gz`](v3/results/) and also published in the Hugging Face dataset
[`TieuDaoChanNhan/egolabel-v3`](https://huggingface.co/datasets/TieuDaoChanNhan/egolabel-v3).

```bash
mkdir v3-verdicts && tar -xzf distill/v3/results/verdicts.tar.gz -C v3-verdicts
# or: hf download TieuDaoChanNhan/egolabel-v3 --repo-type dataset --include "*judged*" --local-dir v3-verdicts
mkdir -p /tmp/v3-results
python distill/v3/reproduce.py --hf v3-verdicts --out /tmp/v3-results > /tmp/v3-results/tables.txt
diff /tmp/v3-results/test_refs.json distill/v3/results/test_refs.json   # same for every JSON file
```

| Output ([`v3/results/`](v3/results/)) | Content |
|---|---|
| `val_scores.json` | every val run (pilot, SFT, GRPO, control, zero-shot): score, with task, no task |
| `pilot.json`, `s1_curve.json`, `s1_seeds.json`, `s2_best.json`, `s2.json` | the val decisions of [`PLAN.md`](PLAN.md) (`v3/decide.py`) |
| `test.json`, `test_refs.json` | EgoLabel-Bench: each checkpoint, group means, paired comparisons |
| `tables.txt` | the script's printout: every table |
| `speed/` | labeling speed (needs a GPU: [`v3/speed.sh`](v3/speed.sh)) |
| `student_screen/` | labeling speed of the candidate students on an A100 (GPU measurement) |
| `val_segments.jsonl`, `test_clusters.json` | inputs of the script: segment ids with their source, episode or task |

Going further back:

| What you check | What you need |
|---|---|
| The verdicts, by re-judging the published labels (`preds*.jsonl` on Hugging Face) | one GPU with about 20 GB, `benchmark.judge` with `Qwen/Qwen3-32B-AWQ` |
| The labels, by relabelling val or the test with the published adapters | one GPU, [`v3/val_eval.sh`](v3/val_eval.sh) for val, `benchmark.label` for the test |
| The adapters, by training again | the gated datasets, the Neon labels (`labels/neon-medium/` on Hugging Face), one GPU per run ([`v3/vm_job.sh`](v3/vm_job.sh)) |

## What is published where

| Where | What |
|---|---|
| this repository | code, the plan, the report, every result JSON, all judge verdicts |
| HF [`TieuDaoChanNhan/egolabel-v3`](https://huggingface.co/datasets/TieuDaoChanNhan/egolabel-v3) | data splits, the Neon training labels, every LoRA adapter (pilot, SFT, GRPO, control), training logs, val and test labels and verdicts |
| HF [`TieuDaoChanNhan/egolabel-val`](https://huggingface.co/datasets/TieuDaoChanNhan/egolabel-val) | the 1,600 val segments with their frames |

The final models: `stage2-grpo/runs/cleaned-ds-s1/adapter_step480` (cleaned, seed 1, the highest val score) and
`stage2-grpo/runs/cleaned-ds-s0/adapter_step480`; human arm `human-ds-s0/adapter_step400`,
`human-ds-s1/adapter_step480`.

## Folder layout

```
distill/
├── README.md, REPORT.md, PLAN.md, THIRD_PARTY.md
├── data/       segment candidates, splits (split_v3.py) and frames for the three sources
├── teacher/    teacher prompts and labeling (rewrite_labels.py --hosted for Neon)
├── sft/        LoRA training (train_lora.py) and val roots
├── rl/         GRPO (grpo.py) and the reward-judge check (check_judge.py)
├── v3/         distill-v3 jobs, decisions (decide.py), reproduction (reproduce.py), speed (speed.sh), results/
├── vm/         job scripts for plain GPU machines
├── tests/      unit tests (no GPU, network or video)
└── results/, analysis/   outputs and tables of the earlier distill-v2 study (its training code is not part of this release)
```

The labeling prompt (`egoant_raw`), the judge and the scoring code are those of [`benchmark/`](../benchmark/).

## Models and versions

| Role | Model | Revision |
|---|---|---|
| teacher | `google/gemini-4-neon` on Vertex AI, effort medium | hosted |
| student | [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | `ebb281ec70b05090aa6165b016eac8ec08e71b17` |
| judge (val and test) | [`Qwen/Qwen3-32B-AWQ`](https://huggingface.co/Qwen/Qwen3-32B-AWQ) | `0499c3ac83fdef8810b907a23894ba91e95eddd8` |
| GRPO reward judge | [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |

Zero-shot references on the test: Qwen3.5-4B (revision above), `OpenGVLab/InternVL3_5-4B`
`481f6e32467eab4e922ccd7fd6cf420441a62331`, `google/gemma-4-E4B-it` `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`;
the others are those of `benchmark/results/egolabel-bench/`. Software: vLLM 0.34.0 for labeling and judging.

## Licenses

HD-EPIC is CC BY-NC 4.0; RoboInter-Data, the Galaxea Open-World Dataset and WGO-Bench are CC BY-NC-SA 4.0.
Every published segment list, label and verdict is for non-commercial research use only. Details:
[`THIRD_PARTY.md`](THIRD_PARTY.md).
