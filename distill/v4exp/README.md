# Mechanism tests after distill-v3

Short, single-seed tests on top of the v3 pipeline. Checkpoints are chosen on the validation set; the
benchmark is run once per arm, on the checkpoint with the best validation score.

| Experiment | Question |
|---|---|
| A: student size | Does a larger (8B) or smaller (2B) student change the result? |
| B: self-rewrite | Does training on the teacher's labels, rewritten by the base student in its own words, help? |

`self_rewrite.py` produces the rewritten labels: the base model labels some segments without training
(`zs`), a judge keeps those that match the teacher but are worded differently as per-source examples
(`shots`), the base model rewrites each teacher label with those examples (`rewrite`), and the judge
rejects rewrites that change the meaning, falling back to the teacher label (`judge`).

## `vm/`

Scripts as run on single-GPU VMs, with code in `~/v4/repo`, data in `~/v4/data`, frames in `~/v4/frames`
and models in `~/v3/models`.

| File | Role |
|---|---|
| `v4_sft.sh`, `v4_grpo.sh` | one SFT or GRPO run; SFT resumes from its last state |
| `fix_labels.py` | marks labels whose segment has no cached frames as failed |
| `driver.sh`, `driver_l40b.sh` | experiment A, 8B |
| `driver2.sh`, `driver3.sh`, `driver4.sh` | experiment B on 8k rows, then 2B. Later versions replace earlier ones after a failure |
| `bfull.sh` | experiment B on the whole SFT pool, from rewrite to benchmark |
| `autotest.sh` | picks the best checkpoint of each arm on validation and runs the benchmark once |
| `alias.sh` | links `adapter_step500` to the last adapter when a run ends before step 500 |

## Results

Validation is the mean of the task and no-task scores. Test is the mean of the four EgoLabel-Bench cells.

| Model | SFT rows | GRPO steps | Val | Test |
|---|---|---|---|---|
| 4B, v3 reference | 34k | 480 | 43.05 | 35.9 |
| 8B | 31.8k | 480 | 43.09 | 34.6 |
| 2B | 8k | 480 | 34.22 | 32.8 |
| 4B, control | 8k | 240 | 37.07 | 31.8 |
| 4B, self-rewrite | 8k | 240 | 38.77 | 35.2 |

The frame shards used here lack some Galaxea episodes, so these runs train on about 6% fewer SFT rows
and 8% fewer GRPO rows than the v3 reference.
