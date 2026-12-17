# Downstream test on LIBERO: setup and details

Summary, results and progress: [plan.md](plan.md).

## Data

| | |
|---|---|
| Benchmark | LIBERO-Goal: simulated Franka Panda arm, one kitchen scene, 10 tasks. All tasks share the scene, so only the instruction says which task to do. |
| Copy | `openvla/modified_libero_rlds`, subset `libero_goal_no_noops`, revision `6ce6aaaaabdbe590b1eef5cd29c0d33f14a08551`, MIT license, 428 demonstrations |
| Made by | the OpenVLA authors (Kim et al., 2024, arXiv:2406.09246, Appendix E), from the LIBERO demonstrations (Liu et al., NeurIPS 2023 Datasets and Benchmarks) |
| Changes from LIBERO | replayed and re-rendered; failed replays dropped; near-zero ("no-op") steps removed. Hence 428, not 500. |
| Why trusted | VLA-Adapter's README trains on this copy, so the released checkpoints were trained on it; OpenVLA and OpenVLA-OFT use it too |
| Instruction | `language_instruction` of each step; the same sentence for every demonstration of a task, written by the LIBERO authors |

## Labels (Relabel and Augment)

The trial runs use the labeler below. The final runs will use the final labeler, with everything else
unchanged.

| | |
|---|---|
| Labeler (trial) | adapter of the label-source study (GRPO with DS, step 240) on Qwen3-VL-4B-Instruct, prompt `egoant_raw` of `benchmark/label.py` |
| Input | 5 scene-camera frames, evenly spread from first to last step (JPEG quality 85). No wrist camera. |
| No task | task line `Episode task (context only): not given`; the labeler never sees the original instruction |
| Use | the label replaces the instruction in every step of its demonstration; nothing else changes |

## Training (both policies)

| | |
|---|---|
| Policy | VLA-Adapter **Pro** (`OpenHelix-Team/VLA-Adapter`, commit `23fa0c9`), from the base VLM `Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b`; not continued from a released checkpoint |
| Inputs | scene and wrist images, robot state, image augmentation |
| Settings | 32 GB GPU configuration of the VLA-Adapter README: LoRA rank 64, batch 8 × accumulation 2 = 16, learning rate 2e-4, no decay |
| Length | 30k steps, fixed in advance; only the 30k checkpoint is reported |
| Seed | `finetune.py` has no seed option |
| Hardware | 1 × RTX 5090, about 9.5 h (Augment: 1 × L40S, about 9 h, checkpoints kept on the machine) |

Against the released `VLA-Adapter/LIBERO-Goal-Pro` (from its README):

| | Released | This pilot |
|---|---|---|
| GPUs | 4 × H100 | 1 × RTX 5090 |
| Effective batch | 64 | 16 |
| Steps | up to 100k | 30k |
| Checkpoint choice | not stated | 30k |

## Test

The policy acts in the LIBERO simulator until the task's goal condition holds or 300 steps pass. No
model or person judges success. Scripts of LIBERO-Para (commit `6338dd0`). LIBERO has no validation
set, so nothing is chosen on test scores.

| | LIBERO-Goal | LIBERO-Para |
|---|---|---|
| Episodes | 10 tasks × 50 fixed start states = 500 | 4,092 task files × 1 |
| Instruction | the dataset's sentence (from the task file name, as in LIBERO) | a rewording (43 kinds) |
| Seed | fixed start states | 7 (the paper averages seeds 7–11) |
| Time | about 1 h | about 10 h |

Published LIBERO-Para results (LIBERO-Para paper, Table 2):

| Model | LIBERO-Goal | LIBERO-Para |
|---|---|---|
| Xiaomi-Robotics-0 | 98.8 | 76.0 |
| π0.5 | 97.6 | 71.4 |
| OpenVLA-OFT (goal) | 97.9 | 64.7 |
| X-VLA | 97.8 | 62.1 |
| VLA-Adapter Pro | 98.2 | 46.3 |
| π0.5 (expert-only) | 78.6 | 39.1 |

The paper concludes that these models find the task by matching the wording rather than by grounding
the objects.

## Checks done

| Check | Result |
|---|---|
| Released checkpoint, LIBERO-Goal, 50 episodes | 49/50 on both machines |
| Released checkpoint, LIBERO-Para, first 40 files | 36/40 on both machines |
| Released checkpoint, LIBERO-Para, all files | 1,933/4,092 = 47.2 (published 46.3) |
| Dataset copy with the original instructions | 0 differences over 428 demonstrations |
| Relabel dataset | 0 differences besides the instruction |
| Augment dataset | 856 episodes: the original files followed by the Relabel files, byte for byte |
| Trial labels, 20 demonstrations | 7/20 judged correct (Qwen3-32B-AWQ); base model 1/20; a person checked the frames show the action |

## Experiments

| # | Experiment |
|---|---|
| E0 | Reference: released checkpoint on both tests |
| E1 | Main: Original vs Relabel vs Augment on both tests |
| E2 | Original tested with one generic instruction for every task: does the policy use the instruction? |
| E3 | Overlap: our labels that equal or nearly equal a LIBERO-Para sentence; LIBERO-Para also without them |

## Weak points a reviewer may raise

| Point | Answer or plan |
|---|---|
| LIBERO-Goal favours Original: it is tested on its training sentences | say so; LIBERO-Para is the fair test |
| Relabel differs in label accuracy and in label variety at once | a control (original sentences reworded per demonstration) would separate them; not in the pilot |
| Our labels may copy LIBERO-Para sentences | E3 |
| The policy may ignore the instruction | E2 |
| One training run per policy, no seed | stated; more runs if the gap is small |
| LIBERO-Para with 1 seed, not 5 | same seed for both; released checkpoint 47.2 vs published 46.3 |
| Training budget below the released checkpoint | fixed in advance, same for both |
| LIBERO in the labeler's training data? | to check: HD-EPIC, RoboInter and Galaxea should not contain it |
| "Original" is one sentence per task by the LIBERO authors, not a human label per video | stated in plan.md |

## Limitations

- One run per policy: a gap of a few points means little (LIBERO-Goal alone: about ±2–3 points).
- Results hold for this training budget.
- Simulated, one scene, 10 tasks; the labeler was trained on real video. LIBERO-Para tests wording only.

## Machines and storage

| | Use |
|---|---|
| RTX 5090 VM | training |
| L40S VM | labeling, judging, testing |
| Project bucket `downstream/runs/<run>/` | every 5k checkpoint |
| Private Hugging Face dataset, folder `pilot/` | both datasets, labels, 30k checkpoints, README |

Test scripts run one episode at a time; several processes in parallel would make them faster without
changing results.

## Files

| File | Does |
|---|---|
| `vm/setup.sh` | builds the environment and downloads checkpoint, data and base VLM |
| `vm/train.sh` | trains one policy |
| `vm/ckpt_sync.py` | uploads checkpoints to the bucket during training |
| `vm/label_libero.sh` | labels every demonstration with our labeler, without the task, and optionally judges the labels |
| `vm/eval_policy.sh` | runs LIBERO-Goal and/or LIBERO-Para for one checkpoint |
| `vm/after_train.sh` | waits for a training run to end, copies its last checkpoint to the test VM and starts the tests |
| `eval/libero_goal.py` | LIBERO-Goal test with the dataset's sentences and LIBERO fixes |
| `tools/libero_rlds.py` | exports frames, writes and checks a dataset copy |
| `tools/collect_results.py` | turns raw test output into `results/<policy>/<test>/` |

## Sources

LIBERO https://github.com/Lifelong-Robot-Learning/LIBERO · LIBERO-Para https://arxiv.org/abs/2603.28301 ·
VLA-Adapter https://github.com/OpenHelix-Team/VLA-Adapter · OpenVLA https://arxiv.org/abs/2406.09246 ·
data https://huggingface.co/datasets/openvla/modified_libero_rlds
