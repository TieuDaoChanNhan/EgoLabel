# Downstream test on LIBERO (pilot)

**Question.** Can a robot policy learn from instructions written by our labeler as well as from the
instructions that come with the dataset? Does it handle reworded instructions better?

Details of every setting, source and check: [setup.md](setup.md).

## The policies

Same robot policy (VLA-Adapter Pro), same 428 demonstrations, same training and test. Only the
instructions differ. The trial runs use the current labeler; the results to report are the final runs,
trained and tested the same way once the final labeler exists.

| | Instructions used in training |
|---|---|
| **Original** | the dataset's own sentence: 1 per task, 10 in all (e.g. "put the bowl on the stove") |
| **Relabel, no task** | 1 per demonstration, written by our labeler from 5 frames, without knowing the task (no metadata at all) |
| **Relabel, task** | 1 per demonstration, written by our labeler from 5 frames and the task name (the dataset's sentence, from the file name); the label rewords it to fit what the frames show |

Trial = labels from the current labeler; final = labels from the final labeler (after the next
distillation round), not run yet. The two Relabel policies cover two uses: a dataset with no
instructions, and a dataset with only a task name per episode.

An Augment policy (each demonstration twice, with the original and the no-task label) was tried and
dropped: it scored 10.2 on LIBERO-Goal and 14.5 on LIBERO-Para, and it hardly used the instruction
(the trial labels often gave one sentence to different tasks).

## Results

Success rate (%). LIBERO-Goal uses the dataset's sentences; LIBERO-Para rewords them.

| Policy | LIBERO-Goal | LIBERO-Para |
|---|---|---|
| Released VLA-Adapter Pro (reference, not ours) | 98.2 (published) | 47.2 (published: 46.3) |
| **Original** | **92.2** | **63.2** |
| **Relabel, no task (trial)** | **45.0** | **32.2** |
| Relabel, no task / task (final) | after the final labeler | |

- Original is 6 points below the released model on LIBERO-Goal but 16 points above it on LIBERO-Para.
  The released model trained on about 13 times more samples; it may fit the exact wording more closely
  (not tested).
- LIBERO-Para by kind of rewording (Original / released / Relabel (trial)): action words
  82.3 / 75.5 / 46.3 (870 files), object words 74.9 / 75.7 / 34.7 (259), both 56.5 / 36.4 / 27.8 (2,963).
- Relabel (trial) is below Original on both tests: its labels often name the wrong object or action.
- E2: with one instruction ("complete the task") for all ten tasks, Original scores 5.4 on LIBERO-Goal
  (92.2 with the right sentences): the policy relies on the instruction to choose the task.
- On LIBERO-Goal, Original has an advantage by design: it is tested on the very sentences it trained
  on. LIBERO-Para is the fair comparison.

## Progress

| | Step | Result |
|---|---|---|
| ✅ | Environment and test pipeline | released checkpoint matches its published scores |
| ✅ | Dataset tools | copies differ from the original only in the instruction |
| ✅ | Trial labels (20 demonstrations) | 7/20 judged correct (base model without our training: 1/20) |
| ✅ | Labels for all 428 | no failures |
| ✅ | Train Original | 30k steps |
| ✅ | Test Original on LIBERO-Goal | 92.2 |
| ✅ | Test Original on LIBERO-Para | 63.2 |
| ✅ | Train Relabel (trial) | 30k steps |
| ✅ | Test Relabel (trial) on LIBERO-Goal | 45.0 |
| ✅ | Test Relabel (trial) on LIBERO-Para | 32.2 |
| ✅ | Augment (trial): train, test | 10.2 / 14.5; dropped |
| ⏳ | Final runs: label (no task, task), train, test | after the final labeler |
| ✅ | E2: Original tested with one instruction for every task ("complete the task") | LIBERO-Goal 5.4 (27/500) |
| ⏳ | Extra check E3 (below) | |

LIBERO-Goal per task (successes out of 50):

| Task | Original | Relabel (trial) | Augment (trial) |
|---|---|---|---|
| open the middle drawer of the cabinet | 43 | 39 | 2 |
| open the top drawer and put the bowl inside | 43 | 18 | 5 |
| push the plate to the front of the stove | 49 | 45 | 3 |
| put the bowl on the plate | 47 | 41 | 9 |
| put the bowl on the stove | 48 | 1 | 3 |
| put the bowl on top of the cabinet | 46 | 11 | 5 |
| put the cream cheese in the bowl | 38 | 2 | 10 |
| put the wine bottle on the rack | 47 | 23 | 0 |
| put the wine bottle on top of the cabinet | 50 | 42 | 3 |
| turn on the stove | 50 | 3 | 11 |

- Relabel (trial) fails on the tasks whose labels name the wrong object or action (below).
- Augment (trial) fails almost everywhere, yet it is not a pipeline fault: the dataset, code, action
  statistics and checkpoint were checked, and on training frames it predicts actions as well as Original
  (mean error 0.034 vs 0.033). It hardly uses the instruction: at the first frame, a nonsense
  instruction and "put the wine bottle on the rack" give the same actions, so in a scene shared by ten
  tasks it cannot tell which task to do. Likely cause (one run, not proven): each frame is trained with
  two instructions for one action, and the trial labels often give the same sentence to different tasks,
  so the instruction looks unreliable. Augmenting needs labels that keep tasks apart.

## Label quality of the trial labeler (what to expect for the trial runs)

Our labels often get the object or the action wrong, in a consistent way:

| Original | Typical label |
|---|---|
| turn on the stove | press the button on the silver plate |
| put the bowl on the stove | pick up the bowl … place it on the weighing scale |
| put the cream cheese in the bowl | pick up the bowl … place it on the plate (wrong task) |

## Decided

- 30k training steps, one run per policy, report the 30k checkpoint, no extra training.
- Labeler sees the scene camera only and never the task.
- Both policies tested with the same code and seed; LIBERO-Para uses all 4,092 files. Machines: L40S
  for all tests except LIBERO-Para of Relabel (trial), run on the RTX 5090; both machines gave identical
  results on the released checkpoint (50 LIBERO-Goal episodes, first 40 LIBERO-Para files).

## To decide

- **E2:** test Original with one generic instruction for every task, to show the policy really uses
  the instruction (about 1 h).
- **E3:** check whether our labels copy LIBERO-Para sentences.
- **Control** to separate label accuracy from label variety (see weak points in setup.md).
- More training runs per policy, if the final gap is small.
