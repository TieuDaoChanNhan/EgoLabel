# Outside labelers: lerobot-annotate and Flora with its native input

Two outside labeling pipelines on the 743 WGO-Bench gold segments, judged and scored exactly like
the other runs here, next to our distilled 4B labeler (distill-v2 selected model, 50.2). Code and
how to rerun: [`outside_labelers/`](../../../outside_labelers/README.md).

## Setup

| | |
|---|---|
| lerobot-annotate | lerobot 0.7.0, subtask module only, temperature 0, thinking off, task given, `plan_max_steps=24`; VLM `Qwen/Qwen3.6-27B` @`1cda14dd`, vLLM 0.33.0 with the `zeroshot-v1` flags (16384 context, 16 sequences, 8 images) |
| Same VLM per gold segment | `benchmark.label` (`egoant_raw`, 5 frames) on the same server, PyAV fallback for the AV1 Galaxea videos |
| Flora native | `nvidia/Flora-Captioner` @`95afc201`, full precision, NVIDIA's `batch_utils` (BEFORE/TARGET/AFTER, 8 Hz, <=64 frames, its prompt), gold segments as targets |
| Judge | `Qwen/Qwen3-32B-AWQ` @`0499c3ac`, as everywhere in `benchmark/` |
| Hardware | one NVIDIA B200 (shared node), 2026-12-01; lerobot-annotate + per-segment run 13 min, Flora 3.2 h, judging minutes |

Flora's `95afc201` and the `669b3f49` used in [`zeroshot-flora/`](../zeroshot-flora/run.md) have
byte-identical weights and configs (only documentation and license changed), so the two Flora runs
differ only in their input. Two environment fixes were needed for vLLM's attention-kernel build on
the B200 (both in `outside_labelers/`); neither touches inputs or outputs.

## Checks

- Setup: Qwen3.6-27B per gold segment here vs `zeroshot-v1`: −0.3 [−2.2, +1.5], not clear.
- Judge: the `zeroshot-v1` Qwen3.6-27B labels re-judged here agree with the committed verdicts on 742/743 segments.
- 0 unjudged segments in every run; 0 empty Flora outputs.

## Results

Accuracy in %, 95% episode-bootstrap intervals; references from `zeroshot-v1/`, `zeroshot-flora/`
and the `distill-v2` branch.

| Labeler | Input | Subset avg. | HomER | DROID | Galaxea |
|---|---|---|---|---|---|
| Ours 4B (distill-v2 selected) | 5 frames, gold cuts | 50.2 [44.3, 56.2] | 41.7 | 55.3 | 53.7 |
| Qwen3.6-27B (`zeroshot-v1`) | 5 frames, gold cuts | 48.7 [42.2, 55.8] | 47.7 | 44.7 | 53.7 |
| Qwen3.6-27B (rerun here) | 5 frames, gold cuts | 48.3 [41.7, 55.4] | 46.8 | 45.3 | 52.8 |
| Flora native | <=64 frames + context, gold cuts | 47.5 [42.3, 53.2] | 41.3 | 46.0 | 55.3 |
| Flora (`zeroshot-flora`) | 5 frames, gold cuts | 38.4 [32.6, 45.2] | 39.8 | 30.0 | 45.5 |
| lerobot-annotate (Qwen3.6-27B) | whole episode, own cuts | 28.6 [23.8, 34.7] | 24.5 | 36.0 | 25.2 |

| A − B | Difference | 95% interval | Clear? |
|---|---|---|---|
| lerobot-annotate − Qwen3.6-27B rerun (same VLM: pipeline effect) | −19.8 | [−25.4, −14.4] | yes |
| Ours 4B − lerobot-annotate | +21.7 | [+16.0, +27.0] | yes |
| Flora native − Flora (`zeroshot-flora`): native input effect | +9.1 | [+3.3, +13.7] | yes |
| Ours 4B − Flora native | +2.7 | [−3.2, +8.7] | no |

## Findings

**Ours vs Flora native: on par.** The difference is not clear. By subset: tie on HomER (+0.4) and
Galaxea (−1.6); our lead is DROID (+9.3, interval [0.0, +19.9]). The two are right on different
segments (127 only ours, 113 only Flora); taking whichever is right would give 61.6% pooled.
Flora's errors are mostly over-specified labels (hand roles, chained actions, wrong colours or
objects); ours are mostly the neighbouring action, which Flora's longer context avoids. Flora is
27B and sees up to 64 frames; ours is 4B and sees 5. Flora was given the gold cuts; end to end with
its own segmenter it would likely score lower.

**Flora's native input is worth +9 points,** almost all on the robot subsets (HomER +1.5, DROID
+16.0, Galaxea +9.8). The Flora paper reports 64.7 on the same gold windows (64.0 / 55.3 / 74.8)
with a Gemini 3.5 Flash judge; with the open judge it scores 47.5.

**lerobot-annotate loses mostly on its cuts.** Its boundary F1 at 1 s is 0.22–0.45 (ceiling with
perfect answers 0.90–0.97, from the 30 s window edges). Its spans often merge several short gold
actions, so those segments share one label. Split by how well its span fits the gold segment
(pooled, same segments, `outside_labelers/report.py`):

| Span IoU with gold | Segments | lerobot-annotate | Same VLM, gold cuts | Difference |
|---|---|---|---|---|
| >= 0.7 | 111 | 50.5 | 63.1 | −12.6 |
| 0.5–0.7 | 187 | 39.6 | 49.7 | −10.2 |
| 0.3–0.5 | 221 | 18.6 | 46.2 | −27.6 |
| < 0.3 | 224 | 12.9 | 39.3 | −26.3 |

On the 60% of segments its span fits poorly (IoU < 0.5) it loses ~27 points; where the cut fits it
still loses ~10 (IoU >= 0.5, subset average 46.5 vs 56.0, interval [−17.9, −0.4]), from its input
(contact sheets at 2 fps) and prompt. Roughly half the gap is cuts, half the rest.

**License note:** `nvidia/Flora-Captioner` was relicensed to Apache 2.0 on 2026-11-26 (previously
NVIDIA non-commercial); `benchmark/THIRD_PARTY.md` still lists the old license. WGO-Bench stays
CC BY-NC-SA, so these results are for non-commercial research use.

## Files

| Path | Content |
|---|---|
| `lerobot-annotate-qwen36-27b/` | `preds`, `judged`, `score_*`; `spans.jsonl` (its own subtasks), `boundaries.json` (cut quality) |
| `zs-qwen36-27b-rerun/` | same VLM per gold segment |
| `flora-native/` | Flora with its native input |
| `judge_check/` | the `zeroshot-v1/zs-qwen36-27b` labels re-judged on the B200 |
| `compare/` | paired comparisons in the table above |
