# EgoLabel-Bench: protocol

EgoLabel-Bench is an evaluation harness for **subtask labeling**. A labeler is given the frames of one
human-cut segment of a manipulation video and must name the step, for example "put the blue bottle
into the transparent bin". Cutting the video into segments is not evaluated: the human cuts are given.

It is a harness, not a dataset: the videos and human labels stay with their owners and are downloaded
from them at pinned revisions. Results are in [`results/egolabel-bench/`](results/egolabel-bench/RESULTS.md).

## 1. What is reported

Each labeler gets four numbers, each with a 95% interval, and one summary score:

| | Task given | No task |
|---|---|---|
| **WGO-Bench** (Macrodata) | label accuracy | label accuracy |
| **FineART-100** (from `lerobot/FineART`) | label accuracy | label accuracy |

- **Label accuracy** is the share of segments whose predicted label the judge accepts against the human
  label. It is the only headline metric.
- **WGO-Bench:** mean of the three subsets (HomER, DROID, Galaxea), each weighted equally, with an
  episode bootstrap.
- **FineART-100:** accuracy over all its segments, with a task bootstrap (Section 4).
- **EgoLabel-Bench score:** the unweighted mean of the four cells, given only for a labeler with all four.
  Each test set and each task mode counts equally; weighting by segments would let FineART-100 (1,396
  segments) outweigh WGO-Bench (743). Segments of the two test sets are never pooled.
- Per-subset scores and error analyses are diagnostics, not headline results.

## 2. Labeler input and judge

| | Setting |
|---|---|
| Input | 5 frames spread evenly over the human segment, longest side 640 px, JPEG quality 85 |
| Prompt | `egoant_raw` (from EgoANT) |
| Decoding | greedy, at most 256 new tokens, thinking disabled where supported |
| Judge | `Qwen/Qwen3-32B-AWQ`, text only (human label, predicted label, episode task), Macrodata rubric, unchanged |

**Task given vs no task.** The two modes differ in one line of the labeler's prompt:

- Task given: `Episode task (context only): <episode task>`
- No task: `Episode task (context only): not given`

The judge always sees the real episode task in both modes. Only the labeler's input changes, so any
difference between the two modes comes from the labeler.

**One rubric for both test sets.** FineART labels are coarser than WGO-Bench labels: one segment is a
whole "put X into Y", where WGO-Bench often has "pick up X" and "place X on Y" as two segments. Because
the human cuts are given, the frames cover the whole event at the dataset's own level of detail, and
the rubric's questions (same action, same object, and same destination where it matters) apply as they
are. One rubric keeps the two test sets on the same scale and keeps the judge's agreement check valid.
The judge is checked against a person on both test sets (Section 5).

## 3. Test sets

**WGO-Bench.** [`macrodata/WGO-Bench`](https://huggingface.co/datasets/macrodata/WGO-Bench) at revision
`1c86a62e5302`: 100 episodes, 743 segments in three subsets (`homer` 470, `robointer_droid` 150,
`galaxea` 123). Prepared by [`wgo_prepare.py`](wgo_prepare.py).

**FineART-100.** 100 episodes of [`lerobot/FineART`](https://huggingface.co/datasets/lerobot/FineART)
(CC-BY-4.0), listed with the dataset revision in [`specs/fineart100_episodes.json`](specs/fineart100_episodes.json):
bimanual teleoperation on ALOHA, 25 tasks (1 to 10 episodes per task), top camera (`cam_high`).
Prepared by [`fineart_prepare.py`](fineart_prepare.py).

- FineART annotates only the start of each subtask, so each segment ends where the next begins and the
  last ends at the end of the episode.
- **Excluded:** the 100 segments labeled "Return to Home Position". The arm returns to its rest pose
  without handling an object, so the step has no object or place to name. This leaves **1,396
  segments**. Segment ids keep their position in the episode, so ids are the same with or without the
  exclusion.
- None of its sources are in the training data of our labelers. WGO-Bench, by contrast, shares two of
  its three subsets (DROID, Galaxea) with sources the labelers are trained on.

| Property | WGO-Bench | FineART-100 |
|---|---|---|
| Segments per episode | 7.4 | 14.0 (after the exclusion) |
| Median segment length | about 5–10 s | about 8 s |
| Label style | "pick up X", "place X on Y" | "Put X into Y" (most labels start with "Put") |
| Distinct tasks | about 62 | 25, with 1 to 10 near-identical episodes each |
| Task wording | instruction-like | title-like ("Stock candles on shelf") |

## 4. Statistics

- **WGO-Bench:** episode bootstrap, 2,000 resamples, episodes resampled within each subset.
- **FineART-100:** the episodes of a task are near copies, so they are not independent. The bootstrap
  resamples the 25 tasks, each with all its episodes and segments (`--cluster task`).
- **Comparing two labelers:** paired bootstrap on the same resampled units; the interval of the
  difference A − B is reported, and a difference is called clear only when that interval excludes zero.
- **EgoLabel-Bench score:** joint bootstrap. Each draw resamples WGO-Bench episodes and FineART-100
  tasks once, scores the four cells of every labeler on that draw and averages them; the paired
  difference of two labelers uses the same draws.

## 5. Checks on the test sets and the judge

- **FineART clips.** A person watched 10 segments, cut exactly as the labelers see them: the camera and
  the action were right in 10 of 10 ([`fineart_clip_check/`](results/egolabel-bench/fineart_clip_check/README.md)).
- **Judge against a person.** 120 pairs (60 per test set, half accepted and half rejected by the judge,
  labels from `Qwen/Qwen3-VL-4B-Instruct`) are rated blind by a person, text only, with the same rubric
  ([`judge_check/`](results/egolabel-bench/judge_check/RATING.md)). Pass: Cohen's kappa of at least 0.6
  on each test set. If a set fails, its numbers are reported with that caveat and the rubric is revisited
  for both sets together. Result, one rater: kappa 0.67 on WGO-Bench and 0.80 on FineART-100 (0.73
  overall, agreement 86.7%), so both sets pass; the judge accepts a little more often than the rater
  ([`RESULTS.md`](results/egolabel-bench/RESULTS.md#judge-check)).
- **Judge against Gemini** (WGO-Bench HomER, 79 pairs released by EgoANT): agreement 89.9%, kappa 0.76;
  the open judge is stricter ([`README.md`](README.md#judge)).

## 6. Labelers

| Labeler | Folder name | Role |
|---|---|---|
| Our labeler: the selected model of **distill-v2** (Qwen3-VL-4B-Instruct + LoRA, GRPO run `cleaned12k_ds_s0`, step 240). Not the final model; the final model comes from distill-v3 and will be added as its own row. | `ours-distill-v2` | main result |
| `Qwen/Qwen3-VL-4B-Instruct` | `qwen3vl4b` | untrained base of our labeler: what training adds |
| `Qwen/Qwen3.6-27B` | `qwen36-27b` | teacher of our labeler |
| `Qwen/Qwen3-VL-8B-Instruct` | `qwen3vl8b` | a larger model of the same family |
| `nvidia/flora-captioner`, 5 frames | `flora` | a dedicated captioning model with the same input as ours |
| `nvidia/Flora-Captioner` with its native input (up to 64 frames with context, its own prompt) | — | reference with a different input; reported only once it covers all four cells |

Every row of the summary covers all four cells on the same segments.

## 7. Out of scope

- Cutting videos into segments (temporal segmentation). The human cuts in `segments.jsonl` remain
  available to anyone who wants to evaluate it.
- Other input formats (more frames, video). The protocol stays at 5 frames; a different input is only
  reported as a separately marked reference.
- Comparison with numbers produced by other harnesses or judges.
- Choosing models on these test sets. Labelers are chosen on the validation set
  ([`README.md`](README.md#choosing-a-model-on-the-validation-set)); EgoLabel-Bench is run once on the chosen model.

## 8. Publishing

- Neither test set is redistributed. Only code, episode and segment ids with revisions, predictions,
  verdicts and scores are published.
- WGO-Bench is CC-BY-NC-SA-4.0 and some evaluated models are non-commercial, so the committed results
  are for non-commercial research use. FineART is CC-BY-4.0 and is credited in
  [`THIRD_PARTY.md`](THIRD_PARTY.md).
