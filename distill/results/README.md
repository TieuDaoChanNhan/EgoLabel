# Results

Every number in [`../REPORT.md`](../REPORT.md) is read from a file in this folder;
[`../analysis/make_tables.py`](../analysis/make_tables.py) prints all report tables from it on a
CPU. Model names follow `<arm>_s<seed>_<samples>`: `cleaned_s0_24000` is the `cleaned` arm, seed
0, after 24,000 training samples. `base` is the zero-shot student.

| Folder | Content |
|---|---|
| [`wgo/`](wgo/) | WGO-Bench test (743 segments): `preds_*`, `judged_*`, `score_*` for zero-shot and the 12k, 16k and 24k adapters of both arms, and `compare_*` (paired comparisons) |
| [`val/`](val/) | the three validation sets (1,600 segments): the same files for zero-shot and every checkpoint (1k to 24k), plus `score_bucket_*` (accuracy by segment length) |
| [`train/<run>/`](train/) | `train_log.jsonl` (loss, learning rate and elapsed time per optimizer step), `run.log`, `dropped_segments.json` |
| [`grpo/`](grpo/) | GRPO from the cleaned 12k adapter, without (`cleaned12k_s0`) and with dynamic sampling (`cleaned12k_ds_s0`): the reward-judge check, the training logs and the 8 rewards of every segment tried (`train/`), validation against the original (`val/`) and the cleaned references (`val_cleaned/`), and the WGO-Bench test (`wgo/`, with `selected_cleaned12k_ds_s0.txt`, the step chosen on validation), with paired comparisons |
| [`teacher/`](teacher/) | teacher wall time and GPU memory while writing the `cleaned` labels, and the teacher choice |
| [`figures/`](figures/) | the report figures, drawn by [`../analysis/make_figures.py`](../analysis/make_figures.py) |
| [`data/`](data/) | split summary and leak checks, filter reports of each source, the Galaxea/WGO-Bench overlap check, the validation sets (gzipped JSONL), and the training pool as segment ids and `order` only |

## Files

| File | Content | Written by |
|---|---|---|
| `preds_<model>.jsonl` | one row per segment: raw reply and parsed label | [`benchmark/label.py`](../../benchmark/label.py) |
| `judged_<model>.jsonl` | the judge's verdict per segment, with the gold and predicted label | [`benchmark/judge.py`](../../benchmark/judge.py) |
| `score_<model>.json` | pooled accuracy, average over subsets (or sources), per-subset accuracy, 95% intervals | [`benchmark/score.py`](../../benchmark/score.py) |
| `compare_<a>_vs_<b>.json` | paired difference `a − b` with a bootstrap over episodes | [`benchmark/compare.py`](../../benchmark/compare.py) |
| `score_bucket_<model>.json` | validation accuracy by segment length | [`sft/score_by_bucket.py`](../sft/score_by_bucket.py) |

`timing.txt` files are append-only logs of every labeling call, including calls that were
repeated. Rows with `wall_s=0` are reruns that found every segment already labeled. The
`wall_s` of about 620 s for the 24k adapters in `wgo/timing.txt`, and the three rows of
1,206 s for the 16k and 24k adapters in `val/timing.txt`, come from a first attempt in which the model server had not started; every
request of that attempt failed, those rows were removed, and the segments were labeled again
(the later rows). No prediction from the failed attempt is in this folder.

`grpo/train/cleaned12k_s0/run.log` starts with the traceback of a first launch whose reward
judge was stopped by a leftover process (connection refused at step 1); the run was started
again from scratch, and its log follows.

## Not here

- **Training labels.** The `cleaned` labels (24,000 rows) and the original labels of the
  training pool are derived from the three sources and are not redistributed here; the pool is
  listed by segment id so it can be rebuilt from the sources.
- **Adapters and frames.** See [`../README.md`](../README.md#not-in-this-repository).
