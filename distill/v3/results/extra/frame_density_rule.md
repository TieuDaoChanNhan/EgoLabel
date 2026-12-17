# Frame-density check: rule fixed before running
Question: does a labeler label better with more frames per segment than the 5 used so far?
Setup: Qwen3-VL-4B-Instruct zero-shot and the v3 final model (cleaned-ds-s0, step 480) on EgoLabel-Bench
(4 cells), 5, 10 and 16 frames, uniform over the segment, everything else unchanged.
This is a diagnostic on the test sets (val has no source video on the machines). It decides only whether
a val-side experiment and a v4 with more frames are worth building; no checkpoint or setting is chosen on it.
Go: the zero-shot score with 10 frames is at least 2 points above 5 frames on the 4-cell mean AND at least
3 of the 4 cells do not drop. A v3 model trained on 5 frames is expected to lose at 10 frames (shift), so it
is only a reference. No go: less than that; then keep 5 frames and say so to the team.
