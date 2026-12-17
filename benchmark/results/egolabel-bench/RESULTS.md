# EgoLabel-Bench results

Label accuracy of five labelers in the four cells of EgoLabel-Bench (protocol: [`../../PROTOCOL.md`](../../PROTOCOL.md)).
Every row covers all four cells on the same segments: WGO-Bench 743 segments, FineART-100 1,396
segments. No run has an unjudged or failed segment.

> **`ours-distill-v2` is not the final labeler.** It is the selected model of distill-v2
> (Qwen3-VL-4B-Instruct + LoRA, GRPO run `cleaned12k_ds_s0`, step 240). The final labeler comes from
> distill-v3 and will be added as its own row.

## Summary

Accuracy in %, 95% interval in brackets. WGO-Bench: subset average, episode bootstrap. FineART-100:
all segments, task bootstrap. **EgoLabel-Bench score:** mean of the four cells, joint bootstrap.
Best in each column in bold.

| Labeler | EgoLabel-Bench score | WGO-Bench, task | WGO-Bench, no task | FineART-100, task | FineART-100, no task |
|---|---|---|---|---|---|
| `qwen36-27b`: Qwen3.6-27B (teacher) | **34.7** [29.2, 40.5] | 48.7 [42.2, 55.8] | **37.0** [30.7, 43.6] | **31.0** [20.7, 43.3] | 22.1 [14.6, 29.5] |
| `ours-distill-v2` (4B, distill-v2 selected model) | 32.9 [28.0, 38.2] | **50.1** [44.4, 56.1] | 28.9 [23.2, 35.2] | 30.5 [20.3, 42.3] | **22.2** [15.4, 28.8] |
| `qwen3vl8b`: Qwen3-VL-8B-Instruct | 25.1 [20.7, 30.3] | 39.7 [33.8, 46.2] | 26.1 [20.9, 31.9] | 18.6 [10.6, 28.4] | 16.2 [9.3, 23.7] |
| `qwen3vl4b`: Qwen3-VL-4B-Instruct (our base) | 19.1 [16.1, 22.3] | 36.7 [30.8, 43.4] | 26.3 [21.4, 31.3] | 9.4 [4.1, 15.4] | 3.9 [2.1, 6.0] |
| `flora`: FLORA captioner, 5 frames | 18.5 [15.6, 21.9] | 38.4 [32.6, 45.2] | 26.4 [21.7, 32.1] | 5.1 [2.0, 8.8] | 4.2 [1.9, 7.3] |

Regenerate the table (without the bold and the names) with

```bash
python -m benchmark.report --runs benchmark/results/egolabel-bench \
    --wgo-root data/wgo --fineart-root data/fineart100 --ref ours-distill-v2 \
    --json-out benchmark/results/egolabel-bench/score.json
```

## Paired comparisons: `ours-distill-v2` minus each labeler

Difference in points with its paired 95% interval; "clear" when the interval excludes zero. Same
metric and bootstrap unit as the summary. Files: [`score.json`](score.json) for the score, [`compare/`](compare/)
for the cells.

| Labeler | EgoLabel-Bench score | WGO-Bench, task | WGO-Bench, no task | FineART-100, task | FineART-100, no task |
|---|---|---|---|---|---|
| Qwen3.6-27B (teacher) | −1.8 [−4.9, +1.0] | +1.4 [−4.0, +6.2] | **−8.1 [−13.1, −3.7]**, clear | −0.5 [−6.4, +4.2] | +0.1 [−3.5, +3.6] |
| Qwen3-VL-8B | **+7.8 [+4.6, +10.5]**, clear | **+10.4 [+4.6, +15.5]**, clear | +2.8 [−1.9, +7.4] | **+12.0 [+5.3, +16.8]**, clear | **+6.0 [+2.6, +8.7]**, clear |
| FLORA, 5 frames | **+14.4 [+10.1, +18.2]**, clear | **+11.7 [+6.3, +16.3]**, clear | +2.6 [−2.4, +7.1] | **+25.4 [+17.2, +34.2]**, clear | **+18.0 [+11.5, +23.8]**, clear |
| Qwen3-VL-4B (base) | **+13.9 [+10.3, +17.1]**, clear | **+13.4 [+8.1, +18.1]**, clear | +2.6 [−1.3, +6.8] | **+21.1 [+14.1, +27.9]**, clear | **+18.3 [+12.6, +23.4]**, clear |

## Findings

1. **Training works, in and out of domain.** Over its untrained base, our labeler gains 13 points on
   WGO-Bench with the task and about 20 points on FineART-100 in both modes. FineART shares no source
   with its training data.
2. **It is close to its 27B teacher overall** (score 32.9 vs 34.7, difference not clear) and matches it
   in three of four cells (within ±1.5 points, not clear), at 4B parameters instead of 27B.
3. **Its weak spot is WGO-Bench without the task:** 8 points below the teacher, a clear difference, and
   no clear gain over the base model there. The labeler was trained with the task always given; the
   distill-v3 plan adds task dropout in training for this case.
4. **Every labeler loses accuracy without the task**: 10 to 21 points on WGO-Bench, 1 to 9 on FineART-100. FineART task names are
   titles ("Stock candles on shelf") whose objects reappear in the step labels, so without them a
   labeler must recognise the objects from the frames alone.
5. **FLORA collapses on FineART** (5.1 and 4.2) while staying close to the Qwen3-VL base models on
   WGO-Bench. Its replies are complete and fluent but describe finer motions ("Move the right hand
   toward the green mat", "Move both hands clear of the stacked cups") where FineART labels a whole
   step ("Put the silver scented candle on the shelf"), and it often names the wrong object from 5
   frames. FineART therefore tests both recognition and the level of detail a labeler chooses.

## FLORA with its native input

[`../../flora_native.py`](../../flora_native.py) runs FLORA with NVIDIA's own pipeline (up to 64 frames at
8 Hz with context before and after the segment, its own prompt) on any prepared test set, with
`--task-mode given|none`. That is a different input from the protocol, so it would be a separately
marked reference, and it is reported only once it covers all four cells. It is much slower than the
5-frame input: on 4× A100 40 GB about 13–14 s per segment (about 9 s of generation plus frame
preparation on the CPU), so about 16 hours for the 4,278 segments of the four cells.

## Judge check

120 label pairs (60 per test set, half accepted and half rejected by the judge, labels from
`Qwen/Qwen3-VL-4B-Instruct`) were rated blind, from the text only, by one person with the judge's rubric
([`judge_check/`](judge_check/RATING.md); report in [`judge_check/report.json`](judge_check/report.json)).
The pass mark was kappa ≥ 0.6 on each test set.

| Test set | Pairs | Agreement | Cohen's kappa | Judge accepts, person rejects | Person accepts, judge rejects |
|---|---|---|---|---|---|
| WGO-Bench | 60 | 83.3% | 0.67 | 6 | 4 |
| FineART-100 | 60 | 90.0% | 0.80 | 5 | 1 |
| All | 120 | 86.7% | 0.73 | 11 | 5 |

Both test sets pass. The judge accepts 50% of the pairs and the person 45%: against a person the judge is a
little lenient, while against Gemini it is stricter (kappa 0.76, [README](../../README.md#judge)). Scores
from this harness may therefore sit slightly above a person's; comparisons between labelers are not
affected, since every labeler is judged the same way. With one rater, the agreement between two people
(the ceiling for any judge) is not measured.

## Where each cell was run

All runs: prompt `egoant_raw`, 5 frames, greedy decoding, judge `Qwen/Qwen3-32B-AWQ` @ `0499c3ac`, vLLM
0.34.0. The scores were all recomputed with the current [`score.py`](../../score.py) from the
committed verdicts, restricted to the segments of the test set.

| Labeler | Revision | WGO-Bench, task | Other three cells |
|---|---|---|---|
| `ours-distill-v2` | adapter `grpo/4b/cleaned12k_ds_s0/adapter_step240` of the dataset repo `TieuDaoChanNhan/egolabel-v2-data`, on `Qwen/Qwen3-VL-4B-Instruct`, served by vLLM with LoRA | RTX 5090 | RTX 5090 |
| `qwen36-27b` | `Qwen/Qwen3.6-27B` @ `1cda14dd`, bf16 | GH200, [`../zeroshot-v1/`](../zeroshot-v1/run.md) | 4× A100 40 GB, tensor parallel 2 ([`gce/vllm_labelers_eval.sh`](gce/vllm_labelers_eval.sh); folder name there `teacher-qwen36-27b`) |
| `qwen3vl8b` | `Qwen/Qwen3-VL-8B-Instruct` @ `0c351dd0` | GH200, [`../zeroshot-v1/`](../zeroshot-v1/run.md) | 4× A100 40 GB (same script) |
| `flora` | `nvidia/flora-captioner` @ `669b3f49`, bf16 with FP32 Gated DeltaNet parameters, [`serve_hf.py`](../../serve_hf.py) `--stop-at-newline` | GH200, [`../zeroshot-flora/`](../zeroshot-flora/run.md) | 4× A100 40 GB, two servers each over 2 GPUs (`--device-map auto`, [`gce/flora_eval.sh`](gce/flora_eval.sh)) |
| `qwen3vl4b` | `Qwen/Qwen3-VL-4B-Instruct` @ `ebb281ec` | GH200, [`../zeroshot-small/`](../zeroshot-small/run.md) | RTX 5090 ([`../../vm/run_eval.sh`](../../vm/run_eval.sh)) |

The FineART-100 runs of `ours-distill-v2` and `qwen3vl4b` were made before the Return to Home Position
exclusion; their predictions and verdicts on the 100 excluded segments are dropped from the committed
files. Both labelers matched 0 of those 100 segments, with and without the task.

[`slurm/`](slurm/) holds equivalent batch jobs for a GH200 cluster (one model per GPU), written for
reruns there.

## Files

| Path | Content |
|---|---|
| `<testset>/<mode>/<labeler>/preds.jsonl` | one row per segment: label, raw reply, task mode |
| `<testset>/<mode>/<labeler>/judged.jsonl` | the judge's verdict per segment |
| `<testset>/<mode>/<labeler>/score.json` | accuracy and 95% intervals |
| `score.json` | the EgoLabel-Bench score of each labeler with its interval, and the paired differences against `ours-distill-v2` |
| `compare/` | paired comparisons of `ours-distill-v2` against each labeler, per cell |
| `fineart_clip_check/` | 10 FineART clips checked by a person |
| `judge_check/` | the judge-versus-person check: blinded sheet, rating page, instructions, the filled-in sheet and `report.json` |
| `gce/`, `slurm/` | the run scripts |
