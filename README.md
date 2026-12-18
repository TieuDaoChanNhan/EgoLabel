# EgoLabel: Distilling a Small Video Subtask Labeler

EgoLabel is a 4B vision-language model (Qwen3-VL-4B-Instruct with a LoRA adapter) that writes a one-sentence
subtask caption for a short segment of manipulation video (5 frames and the episode task in, one caption out).
It is distilled from a proprietary frontier teacher with supervised fine-tuning and GRPO, and runs on a single
consumer GPU. This repository holds the paper, the code for every experiment in it, and every result file the
paper's numbers are computed from.

| Folder | Content |
|---|---|
| [`paper/`](paper/) | the paper (`main.tex`, `main.pdf`), the script that writes every number in it from committed result files, and those result files |
| [`distill/`](distill/) | data preparation, teacher labeling, SFT, GRPO, checkpoint selection, mechanism tests (student relabeling, open teacher, larger student) |
| [`benchmark/`](benchmark/) | EgoLabel-Bench: labeling, LLM judge, scoring, zero-shot baselines, frame-density runs |
| [`outside_labelers/`](outside_labelers/) | the FLORA captioner and the LeRobot annotation pipeline as baselines |
| [`downstream/`](downstream/) | the robot-policy test (RoboCerebra, plus the earlier LIBERO pilot) |

[`REPRODUCE.md`](REPRODUCE.md) maps every table and figure of the paper to the code and data that produce it.

## Models and data

The trained adapters, teacher labels, data splits, test predictions and judge verdicts are in the Hugging Face
collection <https://huggingface.co/collections/TieuDaoChanNhan/egolabel>. Training and test videos come from their
owners (HD-EPIC, RoboInter-Data, Galaxea Open-World Dataset, WGO-Bench, FineART-100, RoboCerebra) and are not
redistributed, except the 5 frames of each of the 1,600 validation segments (`egolabel-val`), shared under the
sources' licenses; the scripts download the rest, some after access approval.

## Quick check: recompute the paper's numbers (CPU, no network)

```bash
cd paper
python make_numbers.py        # reads results/, writes numbers.tex and tables/
latexmk -pdf main.tex
```

## License

Code: Apache License 2.0 (see [`LICENSE`](LICENSE)). Third-party code and data keep their own licenses; see
`distill/THIRD_PARTY.md` and `benchmark/THIRD_PARTY.md`.
