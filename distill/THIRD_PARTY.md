# Third-party data, models and code used by `distill/`

## Summary

| Item | Used for | Version | License |
|---|---|---|---|
| [HD-EPIC](https://hd-epic.github.io/site) annotations and video | training and validation segments (egocentric human video, kitchens) | annotations commit `9a47a428a90d83a2fd5d87356afe97bef5649989` | CC BY-NC 4.0 |
| [RoboInter-Data](https://huggingface.co/datasets/InternRobotics/RoboInter-Data), DROID subset | training and validation segments (single-arm robot, exterior camera) | revision `0208b79c34eca4d214cdb5d07f5ae0f7cc634340` | CC BY-NC-SA 4.0 (gated) |
| [Galaxea Open-World Dataset](https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset) | training and validation segments (bimanual robot, head camera) | revision `df670d8dc3f2b369f55d28a3428b8639f0dab37d` | CC BY-NC-SA 4.0 (gated) |
| [WGO-Bench](https://huggingface.co/datasets/macrodata/WGO-Bench) | test set | revision `1c86a62e5302` | CC BY-NC-SA 4.0 |
| [`hd-epic/hd-epic-downloader`](https://github.com/hd-epic/hd-epic-downloader) | downloading HD-EPIC video | commit `d3431a3a9051cbcadeca98fbb86137605a017525` | see repository |
| [`cyankiwi/Qwen3.6-27B-AWQ-INT4`](https://huggingface.co/cyankiwi/Qwen3.6-27B-AWQ-INT4) (from [`Qwen/Qwen3.6-27B`](https://huggingface.co/Qwen/Qwen3.6-27B)) | teacher (the `cleaned` training labels) | `46d3c4aca0cfa475e99283abe9fb1254df1eef03` | Apache 2.0 |
| [`Qwen/Qwen3-VL-4B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct) | student (LoRA fine-tuning) | `ebb281ec70b05090aa6165b016eac8ec08e71b17` | Apache 2.0 |
| [`Qwen/Qwen3-32B-AWQ`](https://huggingface.co/Qwen/Qwen3-32B-AWQ) | judge | `0499c3ac83fdef8810b907a23894ba91e95eddd8` | Apache 2.0 |
| [`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) | GRPO reward judge; candidate and selected new student | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` | Apache 2.0 |
| [`Qwen/Qwen3.5-2B`](https://huggingface.co/Qwen/Qwen3.5-2B) | candidate student (zero-shot screen only) | `15852e8c16360a2fea060d615a32b45270f8a8fc` | Apache 2.0 |
| [`BAAI/RoboBrain2.5-4B`](https://huggingface.co/BAAI/RoboBrain2.5-4B) | candidate student (zero-shot screen only) | `ec4b3bf5e969b48ad17df432b479c10402a0079b` | Apache 2.0 |
| [`nvidia/Cosmos-Reason2-2B`](https://huggingface.co/nvidia/Cosmos-Reason2-2B) | candidate student (zero-shot screen only; gated) | `9ce19a195e423419c349abfc86fd07178b230561` | NVIDIA Open Model License |

The labeling prompt, judge rubric and scoring code come from [`benchmark/`](../benchmark/), whose sources (including the FLORA captioner used as a reference point) are listed in [`benchmark/THIRD_PARTY.md`](../benchmark/THIRD_PARTY.md).

## HD-EPIC

- [`data/download_hdepic.py`](data/download_hdepic.py) imports the official downloader's `choose_files` and `download_file` functions unchanged and adds a resumable progress file and bounded per-file retries.
- **License.** The project website (Download section, "Copyright") and the readme of the Bristol data deposit both state the Creative Commons Attribution-NonCommercial 4.0 International License. Commercial licenses are offered by the authors on request.

## RoboInter-Data (DROID subset)

- Only `Annotation_with_action_lerobotv21/lerobot_droid_anno/` is used; the RH20T part is not.
- Episodes behind WGO-Bench's `robointer_droid` subset are excluded from every split, using the list in [`benchmark/results/wgo_robointer_episodes.json`](../benchmark/results/wgo_robointer_episodes.json).
- **License.** At the pinned revision, the access form of the dataset (titled "RoboInter-Data community license agreement") states that all data and code in the repository are under CC BY-NC-SA 4.0; accept it on the Hugging Face page before downloading. The card's License section also refers to the original licenses of RoboInter, DROID and RH20T. The RoboInter code repository is MIT-licensed, which covers its code, not the data. The official DROID pages we read state no license for the video, so this project follows the dataset's own CC BY-NC-SA 4.0 statement.

## Galaxea Open-World Dataset

- Annotations and video are streamed from the pinned revision ([`data/galaxea_segments.py`](data/galaxea_segments.py), [`data/galaxea_frames.py`](data/galaxea_frames.py)); only segments with an English label are used.
- WGO-Bench's `galaxea` subset comes from the RoboCOIN Galaxea R1-Lite collection (its `metadata` column), a different collection; [`results/data/galaxea_wgo_source_episodes.json`](results/data/galaxea_wgo_source_episodes.json) records the check that no episode overlaps.
- **License.** The dataset card states that all data and code in the repository are under CC BY-NC-SA 4.0, under a "Galaxea community license agreement" that is accepted through the access form on Hugging Face. (The project website's own page license, CC BY-SA 4.0, covers the website, not the dataset.)

## WGO-Bench

Used only as a test set, through [`benchmark/`](../benchmark/README.md). Its license field is CC BY-NC-SA 4.0; the card states no separate terms for predictions or results. Predictions and verdicts committed here contain the benchmark's gold labels, so they carry the same license.

## Consequence for this project

Every data source is non-commercial, and three of the four are share-alike. Everything derived from them here (segment lists, predictions, judge verdicts, and the trained adapters, which are not published) is for **non-commercial research use only**, under the license of the source each item comes from. Where an item mixes sources (for example the training pool), the most restrictive terms apply: CC BY-NC-SA 4.0. The models used (teacher, student, judge) are Apache 2.0 and add no further restriction.

This is a reading of the license texts, not legal advice.
