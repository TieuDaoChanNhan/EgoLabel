# Downstream test on RoboCerebra

**Question.** A robot dataset has, for each demonstration, only the overall task and the boundaries of its steps. Can
instructions written by our labeler (B) for each step train a policy about as well as the dataset's own step texts?

## Setup (fixed before any result)
- Data: 100 training demonstrations of [RoboCerebra](https://huggingface.co/datasets/qiukingballball/RoboCerebra), seed 0,
  80 coffee table / 13 kitchen table / 7 study table. Two lack `demo.hdf5` upstream, so 98 are used.
- Each demonstration is replayed once in the simulator with the scene as shipped (no texture or object-shift
  copies), no-op frames dropped, one training episode per annotated step (`convert.py`).
- Policy: VLA-Adapter Pro, 30k steps, the settings of the LIBERO test (`../vm/train.sh`).
- Two policies, identical except the instruction: **Dataset** (the dataset's step text) and **Ours** (B's label from 5
  frames of the step plus the overall task).
- Evaluation: the RoboCerebra bench, `Ideal` cases first, their step texts and their fixed switching rule, ported from
  their OpenVLA-OFT evaluation to VLA-Adapter. Main number: subtask success rate. Second: episode success rate.

## Label check before training
B's labels are judged against the dataset's step texts (Qwen3-32B-AWQ). Training goes ahead if at least 60% match;
otherwise the result is reported and no policy is trained on them without a new decision. Qwen3.6-27B and the
untrained Qwen3-VL-4B label the same steps as references.

## What the result can and cannot say
- Ours close to Dataset: B's step labels can replace step annotation on this benchmark, given the step boundaries.
- Ours is not expected to beat Dataset. One training run per policy: a few points are within noise.
- Nothing about planning: the evaluation gives the policy the step texts.

## Label check (887 steps of the 98 demonstrations, task given)
| Labeler | Judged the same as the dataset's step text |
|---|---|
| Ours (B) | 34.7% (308/887) |
| Qwen3.6-27B (AWQ) | 32.0% (284/887) |
| Qwen3-VL-4B, untrained | 18.3% (162/887) |

B is below the 60% bar fixed above, so no policy is trained on its labels without a new decision. Its errors are real
ones: wrong or generic object ("the object"), wrong action, a pick-up written for a placing step.

## Longer training (fixed after seeing the 30k results, before any run at 90k)
At 30k steps both policies are weak (subtask success 10.0% with the dataset's sentences, 2.6% with ours, Ideal cases).
Both policies are trained again from scratch with 90k steps (same recipe otherwise) and their 90k checkpoints are
evaluated the same way. Both the 30k and the 90k numbers are reported, whatever they are. No other checkpoint is
chosen for the report.
