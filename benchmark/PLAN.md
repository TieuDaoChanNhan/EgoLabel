# EgoLabel-Eval: plan

EgoLabel-Eval is an evaluation harness for **subtask labeling**. A labeler is given the frames of one
human-cut segment of a manipulation video and must name the step, for example "put the blue bottle
into the transparent bin". Cutting the video into segments is not evaluated: the human cuts are given.

It extends the WGO-Bench harness in this folder with a second test set (FineART-100) and a second input
mode (no task). It is a harness, not a dataset: the videos and human labels stay with their owners and
are downloaded from them at pinned revisions.

## 1. What is reported

Each labeler gets four numbers, each with a 95% interval:

| | Task given | No task |
|---|---|---|
| **WGO-Bench** (Macrodata) | label accuracy | label accuracy |
| **FineART-100** (from `lerobot/FineART`) | label accuracy | label accuracy |

- **Label accuracy** is the share of segments whose predicted label the judge accepts against the human
  label. It is the only headline metric.
- **WGO-Bench:** mean of the three subsets (HomER, DROID, Galaxea), each weighted equally, with an
  episode bootstrap. This is unchanged from the current harness.
- **FineART-100:** accuracy over all its segments, with a **task bootstrap** (Section 4).
- The two test sets are never averaged into one number.
- Diagnostics, such as per-subset scores and error types, go in an appendix and are not headline results.

## 2. Protocol

Everything except the test data and the task line is the protocol already used for WGO-Bench:

| | Setting |
|---|---|
| Input | 5 frames spread evenly over the human segment, longest side 640 px, JPEG quality 85 |
| Prompt | `egoant_raw` (from EgoANT) |
| Judge | `Qwen/Qwen3-32B-AWQ`, text only, Macrodata rubric, unchanged |
| Decoding | greedy, served with vLLM |

**Task given vs no task.** The two modes differ in one line of the labeler's prompt:

- Task given: `Episode task (context only): <episode task>`
- No task: `Episode task (context only): not given`

The judge always sees the real episode task in both modes. Only the labeler's input changes, so any
difference between the two modes comes from the labeler. The no-task line is the one used when the
labeler is trained with task dropout, so a trained labeler sees the same wording at test time.

**Why the rubric is not changed for FineART.**
- FineART labels are coarser than WGO labels: one segment is a whole "put X into Y", where WGO often
  has "pick up X" and "place X on Y" as two segments.
- Because the human cuts are given, the frames already cover the whole event at FineART's level of
  detail. The rubric's questions (same action, same object, and same destination where it matters)
  apply to it as they are.
- One rubric keeps the two test sets on the same scale, and keeps the judge's check against Gemini
  valid.
- The judge is checked on FineART before its numbers are used (Section 3, step 3).

## 3. FineART-100

**What it is.** 100 episodes of `lerobot/FineART` (CC-BY-4.0): bimanual teleoperation on ALOHA, 25
tasks (1 to 10 episodes per task), 1,396 human subtask segments. The 100 segments labeled "Return to
Home Position" are removed before any labeler is scored: the arm returns to its rest pose without
handling an object, so the step carries no object or place to name. Segment ids keep their position
in the episode, so ids are the same with or without the exclusion. None of its sources are in the training
data of our labelers. WGO-Bench, by contrast, shares two of its three subsets (DROID, Galaxea) with
sources we train on.

**How it differs from WGO-Bench, and what that means for the harness:**

| Property | WGO-Bench | FineART-100 | Effect on the harness |
|---|---|---|---|
| Source format | one video per episode, segments as a table | LeRobot v3: several cameras, episodes concatenated into shared mp4 files | a new prepare step that writes the same `segments.jsonl` layout |
| Human segments | start and end, gaps allowed | start times only | each segment ends where the next begins; the last ends at the end of the episode |
| Segments per episode | 7.4 | 15.0 | none |
| Median segment length | about 5–10 s | 8.2 s | 5 frames still cover a segment |
| Label style | "pick up X", "place X on Y" | "Put X into Y" (80% of labels start with "Put") | rubric unchanged (Section 2); the "missing destination" rate is reported as a diagnostic |
| Position words ("bottom", "right") | 34% | 33% | judge check (step 3) |
| Distinct tasks | about 62 | 25, with 1 to 10 near-identical episodes each | task bootstrap (Section 4) |
| Task wording | instruction-like | title-like ("Stock candles on shelf") | task given is much easier than no task |

**Steps, each with a check before the next:**

1. **Episode list.** Use the 100 episode indices listed in `wgo-bench-open-judge`
   (`results/fineart-100/gold/selection.json`: 100 episodes over 25 tasks, seed 20261204), with the dataset
   revision pinned.
   *Check:* 100 distinct episodes over 25 tasks; no episode is one of the 10 in the FineRobotics sample set.
2. **Prepare** (`benchmark/fineart_prepare.py`).
   - Download only the parquet and video files these episodes need.
   - Take the top camera (ALOHA `cam_high`), and cut one mp4 per episode using the episode's
     timestamps in the shared file.
   - Write `segments.jsonl` with `subset = "fineart"`. The `task` field comes from the episode's task
     in the dataset's task table, and `label` from its subtask annotations.
   - Record the camera key, codec and fps.
   - Drop the segments whose label is in `excluded_labels` of the episode list ("Return to Home Position").
   *Check:* 100 episodes and 1,396 segments (1,496 before the exclusion); each segment's frames decode; a few clips are spot-checked
   by eye against their labels; `label.py`, `judge.py` and `score.py` read the file unchanged.
3. **Judge check, on both test sets at once.**
   - Take 120 pairs (human label, label predicted by `Qwen/Qwen3-VL-4B-Instruct`): 60 from FineART-100 (spread over the 25 tasks) and 60
     from WGO-Bench (20 per subset). In each set, half are pairs the judge accepted and half it
     rejected.
   - The pairs are shuffled into one sheet. The person does not see the judge's verdict or which test
     set a pair comes from. They read the two labels and the task (text only, no video) and mark
     match or no match using the rubric.
   - A second person rating the same sheet is welcome: it gives the person-to-person agreement, the
     realistic ceiling for any judge.
   *Check:* Cohen's kappa between person and judge is at least 0.6 on each test set. If not, stop and
   decide on the rubric explicitly. Any new rubric is then re-run on both test sets, and both are
   reported with it.
4. **Runs.** Run all models (Section 5) in both modes.
5. **Scoring.** Add the task bootstrap to `score.py` and `compare.py`.
   *Check:* WGO-Bench scores recomputed from the committed verdicts are identical to the published
   ones.

## 4. Statistics

- **WGO-Bench:** episode bootstrap, 2,000 resamples, as now.
- **FineART-100:** the episodes of a task are near copies, so they are not independent. The
  bootstrap resamples the 25 tasks, each with all its episodes and segments. Tasks are unequally
  represented (1 to 10 episodes), so the task average is reported next to the headline as a diagnostic.
- **Comparing two labelers** uses a paired bootstrap on the same resampled units, and reports the
  interval of the difference A − B.
- If the FineART interval is wider than ±6 points, the set is grown with **new tasks** (FineART has
  151), not with more episodes of the same tasks. Any growth is written down before new runs, and the
  enlarged set gets a new name (for example FineART-200).

## 5. Labelers

All are run in all four cells.

| Group | Labeler | Why |
|---|---|---|
| Required | Our labeler (current; replaced by the final one when it is trained) | main result |
| | `Qwen/Qwen3-VL-4B-Instruct` (untrained base of our labeler) | what training adds |
| | `Qwen/Qwen3.6-27B` (teacher of our labeler) | do we match the teacher, in and out of domain |
| | `nvidia/Flora-Captioner`, 5 frames | a dedicated captioning model, same input as ours |
| Should have | Our labeler trained on human labels (the "human" arm) | teacher labels vs human labels, out of domain |
| | `Qwen/Qwen3-VL-8B-Instruct` | a larger model of the same family |
| Reference, marked as a different input | Flora with its native input (up to 64 frames and context) | fair to Flora |
| Optional | `Qwen3.8-27B` (AWQ), `Qwen/Qwen3-VL-2B-Instruct`, a closed model if someone runs it | newer generation, smallest size, closed ceiling |

Results that already exist for WGO-Bench with the task given are reused, with their run folders as
they are. Every other cell is a new run.

## 6. Compute and output

- **Machine:** one RTX 5090 (32 GB). The labeler and the judge are served one after the other.
  FineART is about twice the size of WGO-Bench in segments. The four required labelers in four cells
  take about half a day, mostly the 27B teacher.
- **Output layout:** `benchmark/results/egolabel-eval/<testset>/<mode>/<labeler>/` with `preds.jsonl`,
  `judged.jsonl`, `score.json` and `run.md`, where:
  - `<testset>` is `wgo` or `fineart100`;
  - `<mode>` is `task` or `notask`.
- **Summary:** one table with four columns, written by `report.py` from the score files.

## 7. Out of scope

- Cutting videos into segments (temporal segmentation). The human cuts in `segments.jsonl` remain
  available to anyone who wants to evaluate it.
- Other input formats (more frames, video). The protocol stays at 5 frames. A different input is only
  reported as a separately marked reference row.
- Comparison with numbers produced by other harnesses or pipelines.
- Choosing models on these test sets. Labelers are chosen on the validation set; EgoLabel-Eval is run
  once on the chosen model.

## 8. Before publishing

- Licenses: FineART is CC-BY-4.0 (credit). Check the WGO-Bench license, and redistribute neither set.
  Publish only code, episode and segment IDs with revisions, predictions, verdicts and scores.
- Credit WGO-Bench (Macrodata), EgoANT (prompt, rubric transcription) and FineART in the README and
  `THIRD_PARTY.md`.
- The judge check (Section 3, step 3) is passed on both test sets and its pairs and ratings are published.

## 9. Open decisions

- Who rates the 120 judge-check pairs (one person, or two for a person-to-person agreement figure).
- Whether "should have" labelers are run before or after the final labeler is trained.

## 10. Work steps

In order. Code is written first and tested on the VM, never on a laptop. A step starts only when the
check of the step before it has passed. Steps marked **(person)** need someone on the team.

**Phase A: code** (this branch)

| # | Work | Files | Check |
|---|---|---|---|
| A1 | No-task mode: `--task-mode given\|none` in the labeler; `none` writes `not given` in the task line; each prediction row records its mode | `label.py`, `tests/` | unit test: the prompt text in each mode; the judge's input is the same in both |
| A2 | FineART episode list: the 100 episode indices, dataset revision, camera key | `fineart100_episodes.json`, `fineart_prepare.py` | 100 episodes over 25 tasks; no overlap with the FineRobotics sample set |
| A3 | FineART prepare: download only the files these episodes use, cut one top-camera clip per episode, write `segments.jsonl` (contiguous segments, episode task, human label) and a manifest | `fineart_prepare.py`, `tests/` | unit test on a small synthetic episode: segment ends, task, label, clip timing |
| A4 | Task bootstrap: `--cluster episode\|task` in scoring and paired comparison; FineART uses `task` | `score.py`, `compare.py`, `tests/` | unit test; with `episode` the WGO output is byte-identical to before |
| A5 | Judge check tools: draw 60 FineART + 60 WGO-Bench pairs (half accepted, half rejected per set) into one shuffled, blinded sheet; read it back and compute kappa per test set | `judge_check.py` (reuses `judge_agreement.py`) | unit test on a filled-in sample sheet |
| A6 | One run script: labeler × test set × mode → label, judge, score; resumable; one log line per stage | `vm/run_eval.sh` | dry run with `--limit 20` on the VM |
| A7 | Summary table: the four cells per labeler, from the score files | `report.py`, `tests/` | unit test on fixture scores |

**Phase B: runs** (RTX 5090 VM)

| # | Work | Check |
|---|---|---|
| B1 | Pull the branch; run the test suite on the VM | all tests pass |
| B2 | Check disk space and the size of the FineART files needed; run the prepare step | 100 episodes, 1,496 segments, all frames decode; manifest committed |
| B3 | **(person)** Spot-check about 10 clips by eye against their labels (camera, timing) | clips show the labelled step |
| B4 | Re-score WGO-Bench from the committed verdicts | identical to the published scores |
| B5 | `Qwen3-VL-4B-Instruct` on FineART, task given | 0 unjudged segments |
| B6 | Draw the 120 judge-check pairs: FineART from B5, WGO-Bench from the committed `Qwen3-VL-4B-Instruct` run | sheet committed |
| B7 | **(person)** Rate the 120 pairs (text only, about 30–40 min); compute kappa per test set | kappa ≥ 0.6 on each, otherwise stop (Section 3, step 3) |
| B8 | Required labelers in the remaining cells: teacher, base 4B, our current labeler, Flora (5 frames) | 0 unjudged segments per run; `run.md` per run |
| B9 | "Should have" labelers (human-label arm, `Qwen3-VL-8B`), then the Flora native reference | same |
| B10 | Write the summary table, the per-run `run.md` files and the README section; commit results | numbers in the README match the score files |

**Phase C: final labeler**

| # | Work | Check |
|---|---|---|
| C1 | When the final labeler is chosen on the validation set, run it in all four cells | same checks as B8 |
| C2 | Paired comparisons: final labeler vs base, vs teacher, vs current labeler | intervals reported as they are |
| C3 | Publishing checklist (Section 8) | done before the branch is made public |
