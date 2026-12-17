# Rating the judge-check sheet

1. Copy `sheet.csv` to `sheet_<your name>.csv`. Do not open `pairs.jsonl`: it holds the judge's
   verdicts.
2. For each row, read the task, the human label (`gold_label`) and the predicted label (`pred_label`).
   There is no video. Judge from the text only.
3. In the `match` column, write `y` if the predicted label describes the same step as the human label,
   and `n` if not. Use the rubric below.
4. Rate every row (120). It takes about 30–40 minutes.

**Accept (`y`) if:**
- the main action is the same;
- the main object is the same;
- the source, destination or direction is the same when it matters to the step;
- the wording differs or uses synonyms;
- it is slightly less detailed than the human label but still identifies the step.

**Reject (`n`) if:**
- the action or the main object is wrong;
- the source, destination or direction is wrong or missing when it matters;
- it describes a different step;
- it is too vague to identify the step;
- it adds an important object or action that is not in the human label.

Ignore grammar, capital letters and timing.
