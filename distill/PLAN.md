# distill-v3: plan

The main experiment. Every rule and threshold below is fixed before any run, and every threshold is
measured inside this experiment; earlier runs only motivate the design.

## 1. Goal

Train **Qwen3-VL-4B** to label a video segment (5 frames → one short instruction) from labels written
by a stronger **teacher**. Question: does a stronger teacher, plus training without the task, make the
student **see** better, not only write in the expected style?

## 2. Terms

| Term | Meaning |
|---|---|
| Original label | the dataset annotators' label |
| Cleaned label | the teacher's rewrite of it, from 5 frames + task + original label (prompt `teacher-v1`) |
| human / cleaned arm | student trained on original / cleaned labels |
| Task dropout | for a fixed 50% of rows the task line reads `not given` |
| Val | 1,600 segments (`TieuDaoChanNhan/egolabel-val`); **score = mean of with-task and no-task** subset averages |
| Test | EgoLabel-Bench, 4 cells; final models only |
| **A beats B** | mean score of A > B **and** the paired bootstrap 95% interval of A − B excludes 0 (val episodes resampled within each source, 2,000 draws; per segment, verdicts averaged over seeds and both modes) |

## 3. Design

| | Setting |
|---|---|
| Student | `Qwen/Qwen3-VL-4B-Instruct`, LoRA r16 / α32 on the language model (+ vision side if the pilot says so) |
| Teacher | `gemini-4-neon`, effort medium, on Vertex AI; chosen in the separate teacher-selection study, where it scored clearly above `Qwen/Qwen3.6-27B` |
| Input | prompt `egoant_raw`, 5 frames (640 px), task dropout 50% in SFT and GRPO |
| Data | 40k pool split by episode: SFT 34k, GRPO 6k |
| Judge | `Qwen/Qwen3-32B-AWQ` for val and test |
| Seeds | pilot 3, SFT 3 (seeds 1, 2 reported only), GRPO with DS 2, GRPO without DS 2, control 2 |

**Task dropout (50/50).**

| | Task line in the student's input |
|---|---|
| 50% of rows | `Episode task (context only): <task>` |
| 50% of rows | `Episode task (context only): not given` |

- Which rows: fixed per segment (`sha256(segment_id + ":dropout-v3")`, lower half dropped), so every arm,
  seed and stage drops the same rows.
- Applies to SFT and GRPO, and to every pilot arm except P3 (rule 2 can turn it off). The label to learn is the same in both cases.
- The teacher always sees the task when writing labels; the reward judge always sees the real task.
- Val and test are scored in both modes; val decisions use the mean of the two.

Motivation: the earlier student matched its teacher with the task but not without it; stronger
teachers score far higher on val; the vision encoder was never trained.

**Where each comparison is made.** All decisions use **val only**; the test is never used to decide.

| Decision | Compared on | How |
|---|---|---|
| Pilot rules 1–2 (vision LoRA, dropout) | val, 1,600 segments | each run labels val twice (task / `not given`); judge `Qwen3-32B-AWQ` vs the original labels; score = mean of the two modes' subset averages; "beats" over the 3 seeds |
| Chosen size per arm | val | seed 0 checkpoints; then 3 seeds at the chosen size |
| GRPO checkpoint, GRPO vs control, DS vs no DS | val | 2 seeds each, same scoring |
| Final numbers only | EgoLabel-Bench (WGO-Bench + FineART-100, task / no task) | once per final model, after all decisions |

Val labeling and judging run on the RTX 5090 VM (vLLM), with the frames stored in the val set.

## 4. Stage 0: pilot

First 4k segments of the SFT order; SFT as in Stage 1; **seeds 0, 1, 2**.

| Arm | Labels | Task dropout | Vision LoRA |
|---|---|---|---|
| P1 | Neon cleaned | 50% | no |
| P2 | Neon cleaned (P1's labels) | 50% | yes |
| P3 | Neon cleaned (P1's labels) | **none** | no |

The pilot also reports the seed SD of the val score (per arm over 3 seeds, pooled over 3 arms).

**Rules** (arm score = mean over 3 seeds):

1. Vision LoRA on if P2 beats P1 and P2 ≥ P1 in the no-task mode.
2. Task dropout 50% kept unless P3 beats P1. The pilot reports P1 vs P3 in each mode (expected: dropout
   raises no-task, may lower with-task a little).

**Result** (val score ×100; `distill/v3/decide.py`; outputs in HF `TieuDaoChanNhan/egolabel-v3`, `stage0-pilot/`):

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean | With task | No task |
|---|---|---|---|---|---|---|
| Base (no training) | | | | 25.7 | 35.5 | 15.9 |
| P1 | 31.86 | 33.34 | 32.64 | 32.61 | 42.41 | 22.81 |
| P2 | 35.07 | 32.14 | 32.88 | 33.36 | 42.89 | 23.83 |
| P3 | 31.12 | 31.33 | 31.01 | 31.15 | 42.47 | 19.84 |

Pooled seed SD: **0.99** points.

| Comparison | Difference | 95% interval | Beats | With task | No task |
|---|---|---|---|---|---|
| P2 vs P1 | +0.75 | −0.47 to +1.96 | no | +0.48 | +1.02 |
| P3 vs P1 | −1.46 | −2.58 to −0.28 | no | +0.06 | −2.97 |

1. Vision LoRA **off**.
2. Task dropout 50% **kept**. As expected, it raises no-task (+2.97) and leaves with-task unchanged.

## 5. Stage 1: SFT

| Setting | Value |
|---|---|
| Arms | human, cleaned |
| Optimizer | AdamW, lr 1e-4, constant after 8 warmup steps (fixed count), batch 16 |
| Data | one pass in the fixed SFT order, task dropout 50% |
| Val points | 4k, 8k, 12k, 16k, 24k, 34k (seed 0, both arms) |
| Seeds 1, 2 | trained up to the chosen size only; reported, not used for any choice |

**Labels:** Neon cleaned labels for the whole SFT pool (34k) and the GRPO pool (6k). Seed 0 of both
arms trains through the whole SFT pool, so the val curve shows where each arm saturates.

A run continues exactly from a saved state (LoRA, optimizer,
step, RNG; saved every 1k).

- **Chosen size** per arm: the seed-0 checkpoint with the highest val score.
- **Both arms go to Stage 2**, each from its chosen size. Val references are the original (human) labels,
  so val favours the human arm's style; the arms are compared on the test, not chosen between on val.
  Val reports the 3-seed mean of each arm.

**Result, seed 0** (val score ×100; with task / no task in brackets; HF `TieuDaoChanNhan/egolabel-v3`, `stage1-sft/`):

| Segments | human | cleaned |
|---|---|---|
| 4k | 32.64 (40.10 / 25.19) | 32.27 (42.62 / 21.92) |
| 8k | 33.17 (41.11 / 25.23) | 33.86 (43.29 / 24.42) |
| 12k | 35.88 (45.90 / 25.87) | 34.51 (44.38 / 24.63) |
| 16k | 34.25 (43.32 / 25.18) | 35.65 (44.01 / 27.29) |
| 24k | **37.55** (46.20 / 28.90) | 36.14 (44.74 / 27.53) |
| 34k | 37.32 (46.41 / 28.23) | **37.96** (46.50 / 29.42) |

Chosen size: **human 24k**, **cleaned 34k** (the whole pool; 33,973 rows, 10 without a label left out in both arms).

**Seeds at the chosen size** (val ×100): human 24k 37.55 / 36.73 / 36.84 (mean 37.04); cleaned 34k
37.96 / 38.53 / 38.41 (mean 38.30). Cleaned vs human: +1.26 [−0.61, +3.07], not a clear difference.

## 6. Stage 2: GRPO and control

| Setting | Value |
|---|---|
| Arms | **GRPO with DS**, **GRPO without DS**, **control**; for each SFT arm (human, cleaned), each from that arm's start, seeds 0 and 1 |
| Start | each SFT arm at its chosen size (seed 0); Stage 2 starts as soon as the sizes are chosen, while SFT seeds 1, 2 run |
| Data | the 6k GRPO segments, task dropout 50% |
| Reward | 1 if valid JSON and the reward judge accepts it against the arm's own label (human arm: original label; cleaned arm: cleaned label) |
| Reward judge | `Qwen/Qwen3.5-4B`; checked before training against the 32B judge on 4,000 val pairs (`distill/rl/check_judge.py`, pass if false accepts ≤ 10% and kappa ≥ 0.70): **passed**, agreement 90.6%, kappa 0.76, false accepts 4.2% |
| Method | Dr. GRPO, 8 samples, temperature 1.0, lr 1e-5, ≤ 480 steps, checkpoint every 80; with DS: dynamic sampling (DAPO, Yu et al., 2025) skips groups whose 8 rewards are all equal and draws again (at most 12 tries) |
| Checkpoint | the highest val score |
| Control | same start, SFT continued on the same 6k with the arm's own labels, seeds 0 and 1 |

| Comparison | Role |
|---|---|
| GRPO with DS vs control | **main question:** GRPO helps only if it beats the control |
| GRPO with DS vs GRPO without DS | ablation: DS helps if with DS beats without DS; reported, does not change the final model |
| GRPO without DS vs control | reported |

**Final model of Stage 2, per SFT arm:** GRPO with DS if it beats the control; else the control.

### Result

Highest-val checkpoint of each run (val ×100, with task / no task):

| Run | Seed 0 | Seed 1 |
|---|---|---|
| Human, GRPO with DS | step 400: **43.97** (50.9 / 37.1) | step 480: **42.87** (50.5 / 35.2) |
| Human, GRPO without DS | step 480: 43.69 (51.3 / 36.1) | step 480: 42.98 (51.6 / 34.4) |
| Human, control | step 1692: 36.42 (45.1 / 27.7) | step 1692: 36.37 (45.2 / 27.5) |
| Cleaned, GRPO with DS | step 480: **43.05** (49.4 / 36.7) | step 480: **43.62** (49.6 / 37.7) |
| Cleaned, GRPO without DS | step 480: 43.00 (49.4 / 36.6) | step 480: 42.21 (48.3 / 36.1) |
| Cleaned, control | step 2251: 37.07 (44.3 / 29.9) | step 2499: 37.01 (46.8 / 27.2) |

Start points: human SFT 24k 37.55, cleaned SFT 34k 37.96. The control does not reach its start point in
either arm; GRPO rises over the 480 steps in all eight runs.

Comparisons (`distill/v3/decide.py`, mean of 2 seeds, difference in points, paired 95% interval):

| Comparison | Human arm | Cleaned arm |
|---|---|---|
| GRPO with DS vs control | **+7.03** [+5.39, +8.67], beats | **+6.30** [+4.66, +7.97], beats |
| GRPO with DS vs GRPO without DS | +0.08 [−0.94, +1.13], does not beat | +0.74 [−0.18, +1.79], does not beat |
| GRPO without DS vs control | **+6.95** [+5.16, +8.67], beats | **+5.56** [+3.85, +7.17], beats |

Cleaned vs human after GRPO with DS: −0.08 [−2.04, +2.00] (val; reported only).

**Final model of Stage 2: GRPO with DS in both arms** (human: seed 0 step 400, seed 1 step 480; cleaned:
step 480 in both seeds).

## 7. Test

EgoLabel-Bench (4 cells), once, on: both arms at their chosen size (3 seeds); for each arm, GRPO with and without DS and control (2 seeds).
Report each seed and the mean. Nothing is chosen on the test. No runs beyond this plan.

### Result

Protocol of `benchmark/PROTOCOL.md`: WGO-Bench subset average with episode bootstrap, FineART-100 all
segments with task bootstrap, score = mean of the four cells. Judge `Qwen/Qwen3-32B-AWQ`. Outputs on HF
`TieuDaoChanNhan/egolabel-v3`, `test/egolabel-bench/`.

Each checkpoint (score; WGO task, WGO no task, FineART task, FineART no task):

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

Paired comparisons (mean over seeds, difference in points, 95% interval from 1,000 joint resamples):

| Comparison | Score | Cells |
|---|---|---|
| Cleaned vs human, SFT | +1.38 [−0.35, +3.06] | +6.2, +3.9, −2.6, −2.0 |
| Cleaned vs human, GRPO with DS (final models) | **+6.34 [+3.75, +8.60]** | +7.7, +8.7, +5.3, +3.7 |
| Cleaned vs human, GRPO without DS | **+6.54 [+3.96, +8.81]** | +7.2, +8.4, +5.8, +4.8 |
| Cleaned vs human, control | +2.39 [+0.00, +4.92] | +5.7, +5.7, −1.9, +0.1 |
| GRPO with DS vs control, human | **+6.24 [+3.48, +8.86]** | +4.8, +5.2, +7.3, +7.7 |
| GRPO with DS vs control, cleaned | **+10.19 [+7.64, +12.42]** | +6.8, +8.2, +14.5, +11.2 |
| GRPO with DS vs without DS, human | +0.03 [−0.89, +0.85] | +1.2, −0.8, −0.8, +0.5 |
| GRPO with DS vs without DS, cleaned | −0.18 [−1.39, +1.15] | +1.6, −0.5, −1.3, −0.5 |

The test agrees with val on GRPO vs control and on DS. It disagrees on cleaned vs human: tied on val,
whose references are the original labels, while the cleaned final model is 6.3 points ahead on the test.

Final models against other labelers (same protocol; the reference rows are those of
`benchmark/results/egolabel-bench/`):

| Labeler | Score | WGO task | WGO no task | FineART task | FineART no task | Cleaned final minus it |
|---|---|---|---|---|---|---|
| `google/gemini-4-neon`, effort medium (the teacher; `benchmark/label_hosted.py`) | 60.2 | 72.3 | 62.8 | 57.8 | 48.1 | −24.56 [−28.50, −20.76] |
| **Cleaned final (4B, mean of 2 seeds)** | **35.7** | 53.1 | 39.5 | 27.8 | 22.4 | |
| Qwen3.6-27B | 34.7 | 48.7 | 37.0 | 31.0 | 22.1 | +0.99 [−3.30, +5.09] |
| distill-v2 selected model (4B) | 32.9 | 50.1 | 28.9 | 30.5 | 22.2 | +2.74 [−0.07, +5.47] |
| Human final (4B, mean of 2 seeds) | 29.3 | 45.4 | 30.8 | 22.5 | 18.7 | +6.34 [+3.75, +8.60] |
| Qwen3-VL-8B-Instruct | 25.1 | 39.7 | 26.1 | 18.6 | 16.2 | +10.55 [+6.28, +14.13] |
| Qwen3-VL-4B-Instruct (base) | 19.1 | 36.7 | 26.3 | 9.4 | 3.9 | +16.62 [+12.55, +19.95] |
| FLORA, 5 frames | 18.5 | 38.4 | 26.4 | 5.1 | 4.2 | +17.15 [+12.63, +20.59] |

The teacher labels each test segment from the frames, with the same prompt as every other labeler; the
cleaned training labels were written by the same teacher starting from the original label
(`distill/teacher/`), and keep its level of detail. The Neon test run cost $121 (4,278 segments).

## 8. Budget

Worst case: size 34k, vision LoRA on, on-demand GPU prices, +25% GPU hours for preemptions.

**Prices**

| Item | Price |
|---|---|
| Neon | $0.0254 / segment measured (val run); **$0.036 planned** (× 1.4) |
| A100 40 GB VM, 1 GPU | $3.67/h on-demand, $2.20/h spot (GCP catalog, us-central1) |
| A100 40 GB VM, 2 GPUs (GRPO) | $7.35/h on-demand, $4.41/h spot |
| SFT speed | 3,430 segments/h planned (0.725 s/seg measured × 1.3 vision × 1.1 40 GB) |

**Teacher**

| Labels | Segments | Cost |
|---|---|---|
| Smoke + pilot (SFT 0–4k) | 4,032 | $103 |
| SFT 4k–34k | 29,951 | $771 |
| GRPO | 6,017 | $155 |
| **All** | 40,000 | **$1,029** |

**GPU**

| Runs | Hours | On-demand | Spot |
|---|---|---|---|
| SFT: pilot 12 × 4k, seed 0 2 × 34k, seeds 1–2 4 × 34k, control 4 × 6k, setup, smoke (+25%) | 112 | $416 | $252 |
| GRPO, for each of 2 arms: with DS 2 × 480 steps, without DS 2 × 480 steps (about half the time per step) (+25%) | 58 | $426 | $256 |
| Val and test on GCP if the RTX 5090 is down | 25 | $93 | $56 |
| **Total** | | **$935** | **$564** |

**Caps**

| | Cap |
|---|---|
| Already spent | $44.91 |
| Teacher (stops in code) | $1,130 |
| GPUs | $640 |
| Reserve (redo a failed run) | $160 |
| **Total** | **$1,975 of $2,000** |

- Labeling stops in code at its spend cap; at the measured rate all labels fit under the teacher cap.
- The smoke test measures the real cost of the cleaned prompt on Vertex; the table is updated before
  the pilot.
- VMs stop when their job ends; a monitor flags idle logs. Spend is checked before each stage.
- The credit covers the whole team project: no other use during this run.
- **Expected:** about $850–1,400.

## 9. Order of work

1. Code (below), unit tests on a VM.
2. Smoke: 32 Neon segments; 50 SFT steps with and without vision LoRA; 10 GRPO steps.
3. Pilot → rules 1–2 → recorded here.
4. Neon labels for both pools → SFT seed 0 of both arms to 34k → chosen size per arm.
5. GRPO with DS, GRPO without DS, control, from each arm; SFT seeds 1, 2 of both arms in parallel.
6. Test → `REPORT.md`.

| Code | Change |
|---|---|
| `data/split_v3.py` | new: episode split, dropout flags |
| `teacher/rewrite_labels.py` | `--hosted` (Vertex): effort, cost log, spend cap |
| `sft/train_lora.py` | `--task-dropout`, `--vision-lora` |
| `rl/grpo.py` | `--task-dropout` |
| `sft/build_eval_root.py` | val in both modes |
| `vm/jobs/*.sh` | GCP job scripts |

Not in this run: other prompts, more frames, a larger student, a dropout sweep, any choice on the test.

## 10. Follow-up: a stronger student

The same pipeline, rerun with a stronger student, to see how much of the result is limited by the
student. Rules fixed before the run, like the rest of this plan.

**Student.** `Qwen/Qwen3.5-4B` (revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`), chosen on val by the
rule of `REPORT.md` §9 (highest zero-shot val among candidates at least 80% as fast as the final model).

**What changes, and what does not.**

| | Setting |
|---|---|
| Arm, seed | cleaned, seed 0 (more seeds later, same settings) |
| LoRA | r16 / α32, every linear projection of the language model: attention, MLP and the Gated DeltaNet projections (`in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`, `out_proj`); 248 modules |
| Prompt | `egoant_raw`, thinking off; the empty thinking block the chat template adds is part of the prompt, not of the answer |
| SFT | as Stage 1: lr 1e-4, 8 warmup steps, batch 16, one pass over the 34k SFT pool, task dropout 50%; val at 4k, 8k, 12k, 16k, 24k, 34k |
| GRPO | as Stage 2, with DS only: Dr. GRPO, 8 samples, temperature 1.0, lr 1e-5, 480 steps, checkpoint every 80, at most 12 tries per step; reward judge `Qwen/Qwen3.5-4B` against the cleaned label |
| Hardware | several GPUs per run (data parallel: each GPU takes part of each batch and gradients are summed, so a step is the same update as on one GPU). GRPO samples up to 4 candidate segments per GPU at once; the policy only changes at the end of a step, and candidates not needed once 4 have a signal are not used, so the segments trained on and their order are the same as one at a time |

**Gates.**

1. Smoke test before training: prompt-prefix check passes; data-parallel SFT loss stays within ±0.05 of
   one-GPU SFT over the same 200 steps (mean of the last 25 steps); the adapter serves in vLLM and labels
   val without failures; LoRA and merged serving agree; 10 GRPO steps run with valid JSON and a
   non-zero reward.
2. Reward judge, before GRPO: `distill/rl/check_judge.py` on the chosen SFT checkpoint's val labels,
   pass if false accepts ≤ 10% and kappa ≥ 0.70. If it fails, GRPO does not start.

**Choices (val only).** SFT size: the checkpoint with the highest val score. GRPO: the checkpoint with the
highest val score. Final model: the GRPO checkpoint if its val score is higher than the chosen SFT
checkpoint's, else the SFT checkpoint.

**Test.** EgoLabel-Bench, 4 cells, once, on the final model. Compared, paired, with the final model of
this plan (cleaned arm) and with `Qwen/Qwen3.5-4B` zero-shot, with the bootstrap of §7. One seed: the
result is reported as such until more seeds are run.
