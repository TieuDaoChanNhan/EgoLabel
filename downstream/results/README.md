# Test results

One folder per policy, one subfolder per test. Each subfolder has:

- `summary.json`: overall success rate, and success per task (LIBERO-Goal) or per kind of rewording
  (LIBERO-Para);
- `episodes.csv`: one row per episode with its outcome (`success` is 1 or 0).

They are made from the raw test output with `downstream/tools/collect_results.py`. The raw output
(every action and robot state of every episode) is in the private Hugging Face dataset, folder `pilot/`.

| Folder | Policy | Test |
|---|---|---|
| `released-goal-pro/libero_goal_50` | released `VLA-Adapter/LIBERO-Goal-Pro` (reference, not trained by us) | LIBERO-Goal, 5 trials per task (setup check) |
| `released-goal-pro/libero_para` | same | LIBERO-Para, all 4,092 task files, seed 7 |
| `original/libero_goal` | **Original**: trained by us on the dataset's own instructions | LIBERO-Goal, 50 trials per task |
| `original/libero_para` | Original | LIBERO-Para, all 4,092 task files, seed 7 |
| `relabel-trial/libero_goal` | **Relabel (trial)**: trained by us on the current labeler's instructions | LIBERO-Goal, 50 trials per task |
| `relabel-trial/libero_para` | Relabel (trial) | LIBERO-Para, all 4,092 task files, seed 7 |
| `augment-trial/libero_goal` | **Augment (trial)**: every demonstration twice, with the dataset's instruction and with the label | LIBERO-Goal, 50 trials per task |
| `augment-trial/libero_para` | Augment (trial) | LIBERO-Para (added when the test ends) |
| `*-final/...` | the same policies with the final labeler | later |

The two policies and the test setup are described in `downstream/plan.md` and `downstream/setup.md`.
