# Distilling a Subtask Labeler for Manipulation Video: Teacher-Cleaned Labels, LoRA SFT and GRPO on Qwen3-VL-4B

**Technical report, distill-v3** · EgoLabel, `distill/`

Every number below is recomputed by [`v3/reproduce.py`](v3/reproduce.py) from the judge verdicts committed in
[`v3/results/verdicts.tar.gz`](v3/results/) (also on Hugging Face); [Section 12](#12-where-the-numbers-come-from)
maps each table to its file. Scores are LLM-judge match accuracy in %, brackets are 95% bootstrap intervals.
The plan, written and fixed before any run, is [`PLAN.md`](PLAN.md); this report follows it and adds nothing
that was chosen after seeing the test.

## Contents

1. [Summary](#1-summary)
2. [Task, data and evaluation](#2-task-data-and-evaluation)
3. [Training setup](#3-training-setup)
4. [Stage 0: pilot](#4-stage-0-pilot)
5. [Stage 1: SFT](#5-stage-1-sft)
6. [Stage 2: GRPO and control](#6-stage-2-grpo-and-control)
7. [Test: EgoLabel-Bench](#7-test-egolabel-bench)
8. [Speed](#8-speed)
9. [Choosing a stronger student](#9-choosing-a-stronger-student)
10. [Follow-up runs](#10-follow-up-runs)
11. [Limitations](#11-limitations)
12. [Where the numbers come from](#12-where-the-numbers-come-from)

## 1. Summary

A hosted frontier model (`google/gemini-4-neon`, the *teacher*) rewrote the original annotations of 40,000
training segments into one consistent label style, looking at the frames (*cleaned* labels). Qwen3-VL-4B was
then trained with LoRA on either the original (*human*) or the cleaned labels, in two stages: SFT, then GRPO
with a small reward judge. A control arm continued SFT on the GRPO data instead. Every choice (pilot rules,
SFT size, GRPO checkpoint, final model) was made on a 1,600-segment validation set; the test, EgoLabel-Bench,
was run once at the end.

| Question | Val | Test |
|---|---|---|
| Cleaned vs human labels, after SFT | +1.26 [−0.61, +3.07], not clear | +1.38 [−0.35, +3.06], not clear |
| Cleaned vs human labels, final models (GRPO with DS) | −0.08 [−2.04, +2.00], not clear | **+6.34 [+3.75, +8.60]**, clear, all 4 cells |
| GRPO with DS vs control, human arm | **+7.03 [+5.39, +8.67]** | **+6.24 [+3.48, +8.86]** |
| GRPO with DS vs control, cleaned arm | **+6.30 [+4.66, +7.97]** | **+10.19 [+7.64, +12.42]** |
| GRPO with vs without dynamic sampling | +0.08 (human), +0.74 (cleaned), not clear | +0.03, −0.18, not clear |

- **GRPO is the main gain.** It beats the control in both arms, on val and test; the control never gets back
  to its SFT starting point.
- **Cleaned labels pay off on the test, not on val.** Val references are the original human labels, so val
  favours the human arm's style; the test has independent gold labels and shows the cleaned arm 6.3 points
  ahead after GRPO.
- **The final cleaned model (35.7)** is on par with Qwen3.6-27B (+0.99 [−3.30, +5.09]), clearly above its base
  Qwen3-VL-4B (+16.6) and Qwen3-VL-8B (+10.6), not clearly above Qwen3.5-4B (+3.8 [−1.4, +8.7]), and far below
  the teacher (−24.6).

## 2. Task, data and evaluation

**Task.** Input: 5 frames sampled evenly from a segment (longest side 640 px) and a task line, either the
episode task or `not given`; prompt `egoant_raw` of [`benchmark/label.py`](../benchmark/label.py). Output:
`{"label": "<one short instruction>"}`.

**Data.** One pool of 40,000 segments from three sources, split by episode into SFT (34k), GRPO (6k) and val, so
no episode is in two splits (`data/split_v3.py`; splits on Hugging Face, `data/split/`).

| Source | Video | Val segments (episodes) |
|---|---|---|
| HD-EPIC | egocentric, kitchens | 1,000 (12) |
| RoboInter-Data, DROID subset | single-arm robot | 300 (98) |
| Galaxea Open-World | two-arm robot, head camera | 300 (275) |

**Data availability.** The videos of the three sources are not redistributed (CC BY-NC and CC BY-NC-SA; revisions
in [`THIRD_PARTY.md`](THIRD_PARTY.md)). They are downloaded from their hosts with `data/download_hdepic.py`,
`data/download_robointer.py` and `data/galaxea_*.py`, and the segments, splits and frames are rebuilt with
`data/*_segments.py`, `data/split_v3.py` and `data/extract_frames.py`. What this study produced is kept in
Hugging Face datasets: the splits, labels, adapters, logs and every val and test output in
`TieuDaoChanNhan/egolabel-v3`, the 1,600 val segments with their frames in `TieuDaoChanNhan/egolabel-val`, and
the 5-frame JPEGs of the training segments in `TieuDaoChanNhan/egolabel-v2-data`. The test sets are built from
their public hosts by `benchmark/wgo_prepare.py` (WGO-Bench) and `benchmark/fineart_prepare.py` with
`benchmark/specs/fineart100_episodes.json` (FineART-100); the last two files are on the branch `benchmark-v2` of
this repository, not on `distill-v3`.

**Validation.** The 1,600 val segments ([`TieuDaoChanNhan/egolabel-val`](https://huggingface.co/datasets/TieuDaoChanNhan/egolabel-val)),
labelled twice (task given / `not given`); the judge compares each label with the original annotation.
Run score = mean over the two modes of the source average (each source counts equally). **A beats B** = A's
mean over seeds is higher by more than T **and** the paired bootstrap interval of A − B excludes 0 (val
episodes resampled within each source, 2,000 draws; [`v3/decide.py`](v3/decide.py)). T is twice the pooled
seed SD where seeds exist (pilot: T = 1.97 points), 0 in Stage 2.

**Test: EgoLabel-Bench** ([`benchmark/PROTOCOL.md`](../benchmark/PROTOCOL.md)). WGO-Bench (743 segments, 100
episodes; subsets homer 470, robointer_droid 150, galaxea 123; score = subset average, bootstrap over episodes)
and FineART-100 (1,396 segments, 25 tasks; pooled, bootstrap over tasks), each with the task given and `not
given`: four cells; **score = mean of the four**. Paired intervals: 1,000 joint resamples of WGO episodes and
FineART tasks.

**Judge.** `Qwen/Qwen3-32B-AWQ` on vLLM 0.34.0, greedy, the WGO-Bench rubric
([`benchmark/judge.py`](../benchmark/judge.py)), for val and test alike.

## 3. Training setup

| | Setting |
|---|---|
| Student | `Qwen/Qwen3-VL-4B-Instruct`, LoRA r16 / α32 on the language model (vision LoRA off, Section 4) |
| Teacher | `google/gemini-4-neon`, effort medium, on Vertex AI; sees 5 frames, the task and the original label (prompt `teacher-v1`, [`teacher/`](teacher/)) |
| Task dropout | 50% of rows read `not given` as the task line, fixed per segment (`sha256(segment_id + ":dropout-v3")`), in SFT and GRPO |
| SFT | AdamW, lr 1e-4, 8 warmup steps, batch 16, one pass in a fixed order |
| GRPO | Dr. GRPO, 8 samples, temperature 1.0, lr 1e-5, up to 480 steps, checkpoint every 80; reward 1 if the reply is valid JSON and the reward judge accepts it against the arm's own training label |
| Dynamic sampling (DS) | groups whose 8 rewards are all equal are skipped and drawn again (at most 12 tries) |
| Reward judge | `Qwen/Qwen3.5-4B`, text only; checked before training against the 32B judge on 4,000 val pairs: agreement 90.6%, kappa 0.76, false accepts 4.2% (pass: kappa ≥ 0.70, false accepts ≤ 10%; HF `stage2-grpo/checks/reward_judge/`) |
| Control | SFT continued on the 6k GRPO segments with the arm's own labels, same start, six checkpoints |

## 4. Stage 0: pilot

First 4k SFT segments, cleaned labels, seeds 0–2. Val score ×100 (with task / no task in the last columns).

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | With task | No task |
|---|---|---|---|---|---|---|
| Qwen3-VL-4B, no training | | | | 25.68 | 35.48 | 15.88 |
| P1: dropout 50%, no vision LoRA | 31.86 | 33.34 | 32.64 | 32.61 | 42.41 | 22.81 |
| P2: P1 + vision LoRA | 35.07 | 32.14 | 32.88 | 33.36 | 42.89 | 23.83 |
| P3: P1 without dropout | 31.12 | 31.33 | 31.01 | 31.15 | 42.47 | 19.84 |

| Rule | Comparison | Difference | Interval | Decision |
|---|---|---|---|---|
| 1. Vision LoRA on if P2 beats P1 | P2 − P1 | +0.75 | [−0.47, +1.96] | **off** |
| 2. Dropout kept unless P3 beats P1 | P3 − P1 | −1.46 (no task −2.97) | [−2.58, −0.28] | **kept** |

## 5. Stage 1: SFT

Seed 0 of both arms trains through the whole SFT pool (33,973 labelled rows) with val checkpoints:

| Segments | Human | Cleaned |
|---|---|---|
| 4k | 32.64 (40.10 / 25.19) | 32.27 (42.62 / 21.92) |
| 8k | 33.17 (41.11 / 25.23) | 33.86 (43.29 / 24.42) |
| 12k | 35.88 (45.90 / 25.87) | 34.51 (44.38 / 24.63) |
| 16k | 34.25 (43.32 / 25.18) | 35.65 (44.01 / 27.29) |
| 24k | **37.55** (46.20 / 28.90) | 36.14 (44.74 / 27.53) |
| 34k | 37.32 (46.41 / 28.23) | **37.96** (46.50 / 29.42) |

Chosen size (highest val): **human 24k, cleaned 34k**. Seeds 1 and 2 at those sizes: human 37.55 / 36.73 /
36.84 (mean 37.04), cleaned 37.96 / 38.53 / 38.41 (mean 38.30); cleaned − human +1.26 [−0.61, +3.07], not a
clear difference. Both arms go to Stage 2.

## 6. Stage 2: GRPO and control

Each arm starts from its chosen SFT checkpoint (seed 0); GRPO with DS, GRPO without DS and the control run with
seeds 0 and 1. Val score of the GRPO checkpoints (seed 0 / seed 1):

| Step | Human, DS | Human, no DS | Cleaned, DS | Cleaned, no DS |
|---|---|---|---|---|
| 80 | 39.39 / 39.97 | 38.84 / 38.47 | 39.12 / 39.63 | 38.81 / 38.03 |
| 160 | 40.98 / 40.95 | 39.77 / 38.72 | 40.43 / 39.92 | 39.74 / 39.10 |
| 240 | 42.54 / 41.06 | 40.32 / 39.61 | 41.43 / 41.42 | 41.52 / 39.86 |
| 320 | 43.15 / 42.77 | 39.23 / 40.81 | 41.74 / 41.82 | 42.09 / 41.11 |
| 400 | **43.97** / 42.86 | 40.32 / 41.32 | 42.07 / 42.50 | 42.27 / 42.09 |
| 480 | 43.41 / **42.87** | **43.69** / **42.98** | **43.05** / **43.62** | **43.00** / **42.21** |

The control's six checkpoints stay at 31.8–36.4 (human) and 35.7–37.1 (cleaned), below the SFT starting points
(37.55 and 37.96). Highest-val checkpoint of each run (val, with task / no task):

| Run | Seed 0 | Seed 1 |
|---|---|---|
| Human, GRPO with DS | step 400: 43.97 (50.87 / 37.08) | step 480: 42.87 (50.53 / 35.21) |
| Human, GRPO without DS | step 480: 43.69 (51.28 / 36.11) | step 480: 42.98 (51.57 / 34.40) |
| Human, control | ctl3: 36.42 (45.12 / 27.71) | ctl3: 36.37 (45.21 / 27.52) |
| Cleaned, GRPO with DS | step 480: 43.05 (49.40 / 36.70) | step 480: **43.62** (49.56 / 37.69) |
| Cleaned, GRPO without DS | step 480: 43.00 (49.43 / 36.57) | step 480: 42.21 (48.27 / 36.14) |
| Cleaned, control | ctl2: 37.07 (44.28 / 29.86) | ctl6: 37.01 (46.81 / 27.21) |

| Comparison (mean of 2 seeds) | Human arm | Cleaned arm |
|---|---|---|
| GRPO with DS vs control | **+7.03 [+5.39, +8.67]**, beats | **+6.30 [+4.66, +7.97]**, beats |
| GRPO with DS vs without DS | +0.08 [−0.94, +1.13] | +0.74 [−0.18, +1.79] |
| GRPO without DS vs control | **+6.95 [+5.16, +8.67]**, beats | **+5.56 [+3.85, +7.17]**, beats |

Cleaned vs human after GRPO with DS: −0.08 [−2.04, +2.00]. **Final model of each arm: GRPO with DS** (the
rule of the plan). The released labeler is the cleaned seed-1 checkpoint (highest val, 43.62).

## 7. Test: EgoLabel-Bench

### 7.1 All checkpoints

Score (WGO task, WGO no task, FineART task, FineART no task):

| Checkpoint | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Human SFT 24k | 22.0 (39.6, 27.1, 12.2, 8.9) | 23.7 (39.4, 26.8, 17.5, 11.0) | 23.3 (40.5, 27.0, 14.7, 11.0) |
| Cleaned SFT 34k | 24.5 (47.0, 31.9, 11.1, 7.9) | 25.2 (45.7, 31.5, 14.0, 9.4) | 23.4 (45.3, 29.2, 11.4, 7.8) |
| Human, GRPO with DS | 29.3 (45.7, 29.7, 22.3, 19.4) | 29.4 (45.1, 32.0, 22.6, 18.0) | |
| Human, GRPO without DS | 30.2 (45.4, 32.7, 23.6, 18.8) | 28.5 (43.0, 30.5, 22.9, 17.5) | |
| Human, control | 23.5 (41.2, 25.8, 16.3, 10.6) | 22.7 (39.9, 25.5, 14.1, 11.4) | |
| Cleaned, GRPO with DS | 35.9 (53.7, 40.4, 27.4, 22.1) | 35.4 (52.4, 38.5, 28.2, 22.7) | |
| Cleaned, GRPO without DS | 34.7 (53.1, 39.8, 26.1, 19.6) | 37.0 (49.8, 40.2, 32.0, 26.2) | |
| Cleaned, control | 23.9 (44.9, 30.8, 8.8, 11.1) | 27.1 (47.6, 31.8, 17.7, 11.2) | |

### 7.2 Paired comparisons (mean over seeds)

| Comparison | Score | Cells |
|---|---|---|
| Cleaned vs human, SFT | +1.38 [−0.35, +3.06] | +6.2, +3.9, −2.6, −2.0 |
| Cleaned vs human, GRPO with DS (final models) | **+6.34 [+3.75, +8.60]** | +7.7, +8.7, +5.3, +3.7 |
| Cleaned vs human, GRPO without DS | **+6.54 [+3.96, +8.81]** | +7.2, +8.3, +5.8, +4.8 |
| Cleaned vs human, control | +2.39 [+0.00, +4.92] (lower bound just above 0) | +5.7, +5.7, −1.9, +0.1 |
| GRPO with DS vs control, human | **+6.24 [+3.48, +8.86]** | +4.8, +5.2, +7.3, +7.7 |
| GRPO with DS vs control, cleaned | **+10.19 [+7.64, +12.42]** | +6.8, +8.2, +14.5, +11.2 |
| GRPO with DS vs SFT, human | **+6.36 [+4.81, +7.89]** | +5.5, +3.8, +7.7, +8.4 |
| GRPO with DS vs SFT, cleaned | **+11.32 [+8.67, +13.77]** | +7.0, +8.6, +15.6, +14.0 |
| GRPO with vs without DS, human | +0.03 [−0.89, +0.85] | +1.1, −0.8, −0.8, +0.5 |
| GRPO with vs without DS, cleaned | −0.18 [−1.39, +1.15] | +1.6, −0.5, −1.3, −0.5 |

The test agrees with val on GRPO vs control and on DS. It disagrees on cleaned vs human: tied on val, whose
references are the original labels, while the cleaned final model is 6.3 points ahead on the test, in every
cell (largest in WGO no task, +8.7).

### 7.3 Against other labelers

Same protocol and judge. The teacher labels each test segment from the frames with the same prompt as every
other labeler (`benchmark/label_hosted.py`; that run cost $121 for 4,278 labels).

| Labeler | Score | WGO task | WGO no task | FineART task | FineART no task | Final cleaned minus it | Final human minus it |
|---|---|---|---|---|---|---|---|
| Teacher, `google/gemini-4-neon` | 60.2 | 72.3 | 62.8 | 57.8 | 48.1 | −24.56 [−28.50, −20.76] | −30.90 [−34.77, −27.43] |
| **Final cleaned (mean of 2 seeds)** | **35.7** | 53.1 | 39.5 | 27.8 | 22.4 | | |
| Qwen3.6-27B | 34.7 | 48.7 | 37.0 | 31.0 | 22.1 | +0.99 [−3.30, +5.09] | −5.34 [−8.75, −2.10] |
| distill-v2 selected model (4B) | 32.9 | 50.1 | 28.9 | 30.5 | 22.2 | +2.74 [−0.07, +5.47] | −3.60 [−6.24, −1.14] |
| Qwen3.5-4B | 31.8 | 44.6 | 31.5 | 32.0 | 19.2 | +3.83 [−1.41, +8.66] | −2.51 [−7.16, +1.59] |
| Final human (mean of 2 seeds) | 29.3 | 45.4 | 30.8 | 22.5 | 18.7 | +6.34 [+3.75, +8.60] | |
| Qwen3-VL-8B-Instruct | 25.1 | 39.7 | 26.1 | 18.6 | 16.2 | +10.55 [+6.28, +14.13] | +4.21 [+0.48, +7.26] |
| Qwen3-VL-4B-Instruct (base) | 19.1 | 36.7 | 26.3 | 9.4 | 3.9 | +16.62 [+12.55, +19.95] | +10.28 [+6.78, +13.13] |
| FLORA, 5 frames | 18.5 | 38.4 | 26.4 | 5.1 | 4.2 | +17.15 [+12.63, +20.59] | +10.81 [+7.00, +13.91] |
| InternVL3.5-4B | 16.6 | 31.4 | 16.4 | 12.9 | 5.9 | +19.04 [+15.16, +22.48] | +12.70 [+9.13, +15.60] |
| Gemma-4-E4B | 10.7 | 24.6 | 12.3 | 4.7 | 1.1 | +25.02 [+20.42, +29.08] | +18.68 [+14.76, +22.01] |

`allenai/Molmo2-4B` could not be served on vLLM 0.34.0 and has no row. The zero-shot 4B rows were run with
`benchmark/results/egolabel-bench/gce/zeroshot_4b.sh` of the benchmark repository.

## 8. Speed

One RTX 5090, vLLM 0.34.0, same server flags, the 743 WGO-Bench segments with the task given, 20 warm-up
segments first ([`v3/speed.sh`](v3/speed.sh), [`v3/results/speed/`](v3/results/speed/)):

| | Final cleaned labeler | Qwen3.5-4B |
|---|---|---|
| Time for 743 segments | 105.2 s | 112.9 s |
| Segments per second | **7.06** | 6.58 |
| Prompt tokens per segment | 1,057 | 1,062 |
| Generated tokens per segment | 15.2 | 16.7 |
| Words per label | 8.1 | 4.4 |

At this rate one such GPU labels about 25,000 segments per hour.

## 9. Choosing a stronger student

The test (Section 7.3) shows that Qwen3.5-4B, zero-shot, is not clearly below the final model. To rerun the
same recipe on a stronger student, candidate bases were screened **on val only**, zero-shot, with the same
labeling script, prompt, frames and judge as every val number above. Rule, fixed before the screen: the
highest val score among candidates that label at least 80% as fast as the final model.

| Candidate | Architecture | License | Val | With task | No task | Segments/s (A100) | vs final model |
|---|---|---|---|---|---|---|---|
| **`Qwen/Qwen3.5-4B`** | hybrid (Gated DeltaNet + attention) | Apache 2.0 | **29.06** | **37.57** | **20.54** | 7.60 | 108% |
| `BAAI/RoboBrain2.5-4B` | Qwen3-VL | Apache 2.0 | 27.27 | 35.66 | 18.89 | 8.73 | 125% |
| `Qwen/Qwen3-VL-4B-Instruct` (the base used here) | Qwen3-VL | Apache 2.0 | 25.68 | 35.48 | 15.88 | | |
| `Qwen/Qwen3.5-2B` | hybrid | Apache 2.0 | 23.10 | 28.01 | 18.19 | 9.68 | 138% |
| `nvidia/Cosmos-Reason2-2B` | Qwen3-VL | NVIDIA Open Model License | 17.42 | 25.27 | 9.57 | 12.99 | 185% |
| Final cleaned model (for speed) | | | 43.62 | 49.56 | 37.69 | 7.00 | 100% |

Speed: vLLM 0.34.0, the 1,600 val segments with the task given, 20 warm-up segments; one A100 40 GB per model
(the final model, Qwen3.5-4B and Qwen3.5-2B on one GPU, the two others on a second GPU of the same machine).
Revisions: Qwen3.5-4B `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`, Qwen3.5-2B
`15852e8c16360a2fea060d615a32b45270f8a8fc`, RoboBrain2.5-4B `ec4b3bf5e969b48ad17df432b479c10402a0079b`,
Cosmos-Reason2-2B `9ce19a195e423419c349abfc86fd07178b230561`.

**Selected: Qwen3.5-4B** (highest val, 108% of the final model's speed). Its LoRA covers every
language-model projection, including those of the 24 Gated DeltaNet layers (`linear_attn.in_proj_qkv`,
`in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`), so that every layer is trained as in Qwen3-VL-4B; thinking
is off in training and labeling.

## 10. Follow-up runs

Three runs after the plan was closed. They change no choice of Sections 1 to 9 and the delivered models stay
those of Section 1. Their numbers do not come from `v3/reproduce.py`: they come from the files in
[`v3/results/extra/`](v3/results/extra/) (`grpo_extension.json`, `student_qwen35.json`, `frame_density.json`),
written from the judge verdicts that are on Hugging Face (`stage2-grpo-extension/`, `student-qwen3.5/`,
`frame-density/`). Val and test scores are defined as in Section 2. Checkpoints are chosen on val only.

### 10.1 The stronger student (Qwen3.5-4B)

The recipe of Sections 3 to 6 on `Qwen/Qwen3.5-4B` (revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`),
cleaned arm, seed 0, one run: SFT on all labelled SFT rows, then GRPO with dynamic sampling from the SFT
checkpoint with the highest val (34k), 480 steps. The reward judge is Qwen3.5-4B, as before. Bold: highest val.

| Checkpoint | Val | Test | WGO task | WGO no task | FineART task | FineART no task |
|---|---|---|---|---|---|---|
| sft-4k | 33.48 | 27.1 | 45.0 | 32.6 | 16.3 | 14.4 |
| sft-8k | 34.75 | 25.8 | 45.4 | 30.4 | 15.0 | 12.3 |
| sft-12k | 37.06 | 28.5 | 46.2 | 32.9 | 20.0 | 14.9 |
| sft-16k | 35.48 | 27.5 | 48.9 | 37.5 | 13.0 | 10.5 |
| sft-24k | 36.58 | 28.5 | 48.5 | 37.2 | 16.4 | 12.0 |
| sft-34k | 39.80 | 26.7 | 48.2 | 34.0 | 13.4 | 11.2 |
| grpo-80 | 39.88 | 28.5 | 50.6 | 34.8 | 16.6 | 12.2 |
| grpo-160 | 39.89 | 31.1 | 52.0 | 37.9 | 19.1 | 15.5 |
| grpo-240 | 40.87 | 31.3 | 52.1 | 38.9 | 18.8 | 15.3 |
| grpo-320 | 41.01 | 32.7 | 51.7 | 40.7 | 20.9 | 17.6 |
| grpo-400 | 41.24 | 33.2 | 53.8 | 42.6 | 19.5 | 17.1 |
| **grpo-480** | 42.39 | 36.0 | 55.3 | 42.1 | 26.0 | 20.8 |
| zero-shot | 29.06 | 31.9 | 44.6 | 31.5 | 32.0 | 19.2 |

- The val-chosen checkpoint (**grpo-480**) scores 36.0 on the test, the same as the
  Qwen3-VL-4B model of the same arm and seed (35.9); the difference is far inside the noise of
  one seed. Changing the student did not pay off.
- SFT lowers the FineART-100 scores below zero-shot (13.4 and 11.2 at 34k, against 32.0 and 19.2); GRPO brings
  back part of them. A likely reason is label style: 25.7% of the cleaned training labels begin with "pick",
  "pick up", "grasp" or "grab", none of the FineART-100 gold labels does (0 of 1,396), and the GRPO-480 model
  starts 68.8% of its FineART-100 labels (task given) that way, against 20.3% for the zero-shot model. This
  shows the shift in style; it is not a test of the cause.
- Val and test move together here only after GRPO; the SFT checkpoints show no link between them (val 33.5 to
  39.8, test 25.8 to 28.5).

### 10.2 GRPO continued to 640 steps

The cleaned run of seed 0 (Qwen3-VL-4B, Section 6) was continued from its step-480 state (optimizer, random
state, position in the GRPO pool) to step 640 with the same settings. The pool is still used once, without
repeating a row: 640 steps go through 5,978 of its 6,017 rows. Bold: highest val.

| Step | Val | Test | WGO task | WGO no task | FineART task | FineART no task |
|---|---|---|---|---|---|---|
| 80 | 39.12 | 27.4 | 46.9 | 33.8 | 17.6 | 11.5 |
| 160 | 40.43 | 31.1 | 48.9 | 36.3 | 22.6 | 16.8 |
| 240 | 41.43 | 34.0 | 51.8 | 37.8 | 26.6 | 19.8 |
| 320 | 41.74 | 35.4 | 52.0 | 39.1 | 28.4 | 22.0 |
| 400 | 42.07 | 34.1 | 53.5 | 37.7 | 25.6 | 19.7 |
| 480 | 43.05 | 35.9 | 53.7 | 40.4 | 27.4 | 22.1 |
| 520 | 43.03 | 36.2 | 54.2 | 39.7 | 28.4 | 22.4 |
| **560** | 43.71 | 35.9 | 54.0 | 39.9 | 27.6 | 22.1 |
| 600 | 43.62 | 37.6 | 53.8 | 40.4 | 31.0 | 25.4 |
| 640 | 43.43 | 38.1 | 54.7 | 41.1 | 31.7 | 24.8 |

- **Val saturates after step 480** (43.0 to 43.7 from 480 to 640); the highest-val checkpoint is step
  560 (43.71, test 35.9).
- The test keeps rising at steps 600 and 640 (37.6 and 38.1), mostly on
  FineART-100. Choosing on val does not pick these checkpoints, and the +1.7 and +2.2 points over step 480 come from
  one seed, so they are reported, not used.
- The pool is used up at 640 steps: a longer run needs more GRPO segments.

### 10.3 Frames per segment (post-hoc diagnostic)

All labelers so far see 5 frames per segment, the teacher included. To see whether this limits the labeler,
EgoLabel-Bench (four cells) was labelled with 5, 10 and 16 frames sampled evenly over the segment, nothing else
changed. The rule was written before the run ([`v3/results/extra/frame_density_rule.md`](v3/results/extra/frame_density_rule.md)).
This is a diagnostic **on the test sets**, outside the plan, run because val has only 5 cached frames per
segment; it decides only whether a version with more frames is worth building, and nothing was chosen on it.

Qwen3-VL-4B, zero-shot:

| Frames | Mean | WGO task | WGO no task | FineART task | FineART no task |
|---|---|---|---|---|---|
| 5 | 19.1 | 37.3 | 25.9 | 9.4 | 3.7 |
| 10 | 20.8 | 37.3 | 26.6 | 12.5 | 6.7 |
| 16 | 22.1 | 36.6 | 27.0 | 15.0 | 9.6 |

The final model (cleaned, seed 0, step 480; trained with 5 frames):

| Frames | Mean | WGO task | WGO no task | FineART task | FineART no task |
|---|---|---|---|---|---|
| 5 | 35.7 | 53.7 | 39.7 | 27.7 | 21.8 |
| 10 | 38.2 | 51.3 | 38.5 | 35.3 | 27.6 |
| 16 | 39.8 | 52.9 | 38.6 | 37.8 | 29.9 |

- More frames raise the mean, almost only through FineART-100; WGO stays flat or drops by one or two points.
- The rule (zero-shot, 10 frames, at least +2.0 on the mean with at least three cells not dropping) was **not**
  met: +1.7 at 10 frames (+3.0 at 16, with WGO task −0.7). The final model, which never saw more than 5 frames,
  gains +2.4 at 10 and +4.1 at 16.
- Cost: labelling speed falls almost in proportion to the number of frames. All 4,278 test segments, vLLM 0.34.0,
  8 parallel requests, frames decoded from the video, time from the `label start` / `label done` lines of each
  cell's `run.log`:

| Labeler, GPU | 5 frames | 10 frames | 16 frames |
|---|---|---|---|
| Final model, 1 L40S (segments/s) | 7.48 | 3.95 | 2.56 |
| Qwen3-VL-4B zero-shot, 1 RTX 5090 (segments/s) | 9.51 | 5.05 | 3.25 |

  Training cost would grow with the number of image tokens as well (not measured).
- Not shown: whether training with more frames helps more, and whether the gain holds on val. The source videos
  of the training and val segments are stored here only as 5 cached frames each; a version with more frames starts
  with downloading the videos again (`data/download_*.py`).

### 10.4 Cost of the teacher labels

From the cost records written with every label (`labels/neon-medium/**/costs.jsonl` on Hugging Face):

| Labels | Segments | Cost (USD) | Per segment |
|---|---|---|---|
| SFT rows, order 0 to 4,000 (the pilot labels, `neon-pilot`) | 4,000 | 102.24 | 0.0256 |
| SFT rows, order 4,000 to 12,000 | 8,000 | 206.10 | 0.0258 |
| SFT rows, order 12,000 to 33,983 | 21,973 | 564.40 | 0.0257 |
| GRPO rows | 6,017 | 154.82 | 0.0257 |
| **All training labels** | **39,990** | **1,027.56** | **0.0257** |

Labelling the same 40,000 segments with the teacher's API again costs the same, about 1,030 USD, so a distilled
labeler pays back only on a larger set, on repeated labelling, or where the video may not be sent to a hosted
model. The GPU cost of training and serving the 4B labeler was not measured in this study.

## 11. Limitations

- **One student, one teacher, one prompt.** The base was not chosen by a zero-shot screen; the screen of
  Section 9 came afterwards. The rerun on the stronger student (Section 10.1, one seed) gives the same test score,
  so the recipe's gain is not tied to this base.
- **Val references are the original labels.** Val therefore cannot show the cleaned arm's advantage; the
  comparison of the arms rests on the test.
- **LLM judge.** Every number is a `Qwen3-32B-AWQ` verdict against one gold label per segment, with no human
  rating in this study. The reward judge (`Qwen3.5-4B`) is from the same family.
- **Small FineART-100 cluster count** (25 tasks) makes its cells noisy; FineART-task is the only cell where the
  final model trails Qwen3.6-27B and Qwen3.5-4B.
- **Two GRPO seeds per run.** GRPO was stopped at 480 steps, where several runs were still improving on val;
  the continuation of one run to 640 steps (Section 10.2) shows val saturating there and the GRPO pool used up.
- **Five frames per segment.** Labelers and teacher see 5 frames; the post-hoc check of Section 10.3 suggests that
  more frames help on FineART-100, untested on val and without training for it.
- **Far from the teacher.** The 4B model recovers about 60% of the teacher's test score.

## 12. Where the numbers come from

All files are in [`v3/results/`](v3/results/), written by `python distill/v3/reproduce.py --hf <verdicts>`;
`tables.txt` is its printout.

| Table | File |
|---|---|
| Section 1, all comparisons | `s1_seeds.json`, `s2.json`, `test.json` |
| Section 4 | `val_scores.json` (`pilot/*`, `zero-shot/qwen3vl4b`), `pilot.json` |
| Section 5 | `val_scores.json` (`s1/*`), `s1_curve.json`, `s1_seeds.json` |
| Section 6 | `val_scores.json` (`s2/*`), `s2_best.json`, `s2.json` |
| Section 7.1, 7.2 | `test.json` |
| Section 7.3 | `test_refs.json` |
| Section 8 | `speed/*.json` (GPU measurement) |
| Section 9 | `val_scores.json` (`zero-shot/*`); speed: `student_screen/speed_a100_*.json` (GPU measurement) |
| Section 10.1 to 10.3 | `extra/student_qwen35.json`, `extra/grpo_extension.json`, `extra/frame_density.json` (rule: `extra/frame_density_rule.md`) |
| Section 10.4 | HF `labels/neon-medium/**/costs.jsonl`, `labels/neon-pilot/costs.jsonl` |
| Reward-judge check (Section 3) | HF `stage2-grpo/checks/reward_judge/` |
| Teacher test cost (Section 7.3) | HF `test/egolabel-bench/*/*/neon-medium/preds.jsonl.costs.jsonl` |

Control checkpoint names `ctl1`–`ctl6` correspond to training steps 1564–1876 (human) and 2187–2499 (cleaned);
the full mapping is in the Hugging Face dataset card.
