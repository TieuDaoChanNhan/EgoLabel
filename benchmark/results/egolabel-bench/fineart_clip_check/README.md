# FineART-100 clip check

A person watched 10 FineART-100 segments, cut exactly as the labelers see them, and answered three
questions per clip: is it the overhead camera, does the action match the human label, and is the cut
clean. `result.json` has the answers.

- Camera: overhead (`cam_high`) in 10 of 10.
- Action matches the label: 10 of 10.
- Cut clean: 7 of 10. In the other 3 the clip ends while the object is still being picked.

The 3 cuts are where the dataset puts them. FineART annotates only the start of each subtask, so a
segment ends where the next begins, and the reference gold of the 100 episodes has the same
boundaries. In 2 of the 3, the next segment has the same label: the annotator split one subtask in
two. Across FineART-100 (after the Return to Home Position exclusion), 503 of 1,396 segments sit
in such a run of equal labels. They are not harder: every labeler scores at least as high on them as on the other
segments, in both task modes (accuracy in %, on the 503 segments in such runs vs the other 893).
They are kept as annotated.

| Labeler | Task given: in runs | Task given: other | No task: in runs | No task: other |
|---|---|---|---|---|
| `ours-distill-v2` | 36.8 | 27.0 | 26.2 | 19.9 |
| `qwen36-27b` | 34.4 | 29.1 | 27.0 | 19.3 |
| `qwen3vl8b` | 22.5 | 16.3 | 20.7 | 13.7 |
| `flora` | 6.2 | 4.5 | 4.6 | 4.0 |
| `qwen3vl4b` | 10.9 | 8.5 | 3.8 | 3.9 |
