# Paper: distilling a subtask labeler into a 4B model

ICLR 2026 template. Every number in the PDF is a LaTeX macro written by a script from a committed result file;
nothing is typed by hand.

```
raw/ (cost records, logs, judge verdicts of the follow-up runs)
  -> paper/derive.py, bootstrap_followups.py -> derived/*.json
judge verdicts (distill/v3/results/verdicts.tar.gz, HF egolabel-v3)
  -> distill/v3/reproduce.py      -> distill/v3/results/*.json
  -> paper/collect.py   -> paper/results/*.json + MANIFEST.json (commit, sha256 of each)
  -> paper/make_numbers.py -> numbers.tex, tables/*.tex
  -> main.tex
```

| File | Content |
|---|---|
| `sources.json` | every result file the paper reads, with its branch and path; `pending` rows have no committed file yet |
| `collect.py` | copies those files into `results/` and writes `results/MANIFEST.json` |
| `analysis_relabel.py` | run where the training labels are; writes `raw/v4/relabel_analysis.json` (what the student's relabeling changed) |
| `make_numbers.py` | writes `numbers.tex` and `tables/` from `results/`; a missing result prints as a red [pending] |
| `main.tex`, `refs.bib` | the paper; red = result not in yet |

Build:

```bash
python paper/derive.py
python paper/bootstrap_followups.py   # needs the branch distill-v3
python paper/collect.py
python paper/make_numbers.py
cd paper && latexmk -pdf main.tex
```

To add a result: commit its JSON on its branch, add a row to `sources.json`, read it in `make_numbers.py`, then
use the macro in `main.tex`.
