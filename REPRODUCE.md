# Reproducing the paper

Paper section numbers refer to `paper/main.tex`. "VM" scripts were run as written on single-GPU machines
(RTX 5090, L40S, A100, GH200) with the layout described at the top of each script; adjust paths for your machine.

## What can be checked without a GPU

| Check | How |
|---|---|
| Every number and table in the paper | `python paper/make_numbers.py` (reads `paper/results/`, `paper/derived/`, `paper/raw/`) |
| Score tables and paired comparisons of the main run | `python distill/v3/reproduce.py --hf <verdicts dir> --out <dir>` using `distill/v3/results/verdicts.tar.gz` (see `distill/README.md`) |
| Cost of the teacher, training hours | `python paper/derive.py` from `paper/raw/teacher_cost/`, `paper/raw/train_logs/` |
| Paired intervals of the follow-up runs | `python paper/bootstrap_followups.py` (needs the verdicts of the follow-up runs, `paper/raw/`) |
| What relabeling changes (Appendix) | `python paper/analysis_relabel.py` on the published teacher labels and student rewrites |

`paper/collect.py`, `paper/collect_teacher_val.py` and `paper/sources.json` record where each result file was copied
from in the development repository; the copies are committed under `paper/results/` with their checksums in
`paper/results/MANIFEST.json`.

## Experiments

| Paper | Experiment | Code | Needs |
|---|---|---|---|
| 2.1, 4.2 | EgoLabel-Bench: test sets, labeling, judge, score | `benchmark/` (`wgo_prepare.py`, `fineart_prepare.py`, `label.py`, `judge.py`, `score.py`), protocol in `benchmark/README.md` | GPU for labeling and for the judge (Qwen3-32B-AWQ) |
| 2.1 | Judge against two annotators; against Gemini verdicts | `benchmark/judge_check.py`, `benchmark/judge_agreement.py`, annotator sheets in `paper/raw/judge_check/` | judge GPU |
| 4.1 | Training data, segments, splits | `distill/data/` | gated datasets |
| 4.1 | Teacher rewriting of the public labels | `distill/teacher/rewrite_labels.py` (`--hosted` for the proprietary teacher) | access to a hosted teacher |
| 4.1, Appx A | Supervised fine-tuning, GRPO, reward judge | `distill/sft/train_lora.py`, `distill/rl/grpo.py`, `distill/rl/check_judge.py`; job scripts `distill/v3/vm_job.sh`, `distill/v3/launch.sh`, `distill/vm/` | one GPU per run |
| 4.1, Appx G | Choosing the reward judge | `distill/rl/check_judge.py`, `paper/raw/reward_judge_check.json` | GPU |
| 2.2, 2.3 | Main comparison, checkpoint choice on validation | `distill/v3/decide.py`, `distill/rl/pick_checkpoint.py`, `distill/v3/val_eval.sh`, `distill/v3/reproduce.py` | verdicts (committed) |
| 2.3 | Student relabeling, open teacher, larger student, self-rewrite | `distill/v4exp/` (`self_rewrite.py`, `vm/bfull.sh`, `vm/v4_sft.sh`, `vm/v4_grpo.sh`, `vm/autotest.sh`) | GPU |
| 2.2 | Zero-shot baselines (Qwen, InternVL, Gemma) | `benchmark/vm/run_zeroshot.sh` | GPU |
| 2.2 | FLORA captioner, LeRobot annotation pipeline | `outside_labelers/`, `distill/v4exp/flora/` | GPU |
| 2.4 | Labeling speed | `distill/v3/speed.sh` | RTX 5090 |
| 2.4, Appx H | Teacher cost, choosing the teacher on validation | `paper/derive.py`, `benchmark/label_hosted.py`, `paper/collect_teacher_val.py` | hosted-model access |
| 3 | More input frames at test time | `benchmark/vm/frames_run.sh` | one GPU |
| Appx E | What relabeling changes | `paper/analysis_relabel.py` | teacher labels (HF) |
| 2.5, Appx I | Robot test: labels, policy training, evaluation | `downstream/rc/` (`convert.py`, `label.sh`, `label_check.py`, `train_ours.sh`, `train_90k.sh`, `eval_after.sh`, `eval_vla.py`, `policy_results.py`) | simulator, GPU for about a day per policy |
| Appx I | Earlier LIBERO pilot | `downstream/vm/`, `downstream/tools/`, `downstream/eval/` | simulator, GPU |

## Known limits of this release

- The hosted teacher (Gemini on Vertex AI) and the hosted comparison models need your own access; the teacher
  labels we obtained are published so that training can be repeated without calling it.
- Some datasets are gated; request access from their owners.
- GPU runs depend on library and driver versions; versions are recorded in the READMEs, `requirements.txt` files
  and `outside_labelers/env/`. Scores of independent runs differ by about one point between seeds (paper, Limitations).
- Job scripts under `*/vm/` assume the directory layout of our machines and may need path edits.

## Earlier study (distill-v2)

The paper also uses a few result files of an earlier, smaller study (`distill-v2`, listed as `v2_*` in
`paper/sources.json`). Those files are committed under `paper/results/`; the code of that study is superseded by
`distill/` and is not part of this release.
