"""A copy of the validation eval root whose reference labels are the teacher-cleaned labels.

The validation sets' own references are each source's original annotation. RL is rewarded
against cleaned labels, so its progress is also measured against the teacher's rewrite of the
validation labels (made with the same prompt as the training labels). Segments whose rewrite
failed are left out.

    python distill/rl/cleaned_val_root.py --root <eval_val> --labels <teacher>/val_preds_cleaned.jsonl \
        --out-root <eval_val_cleaned>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark.common import read_jsonl, write_jsonl  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out-root", type=Path, required=True)
    args = ap.parse_args()

    cleaned = {r["segment_id"]: r for r in read_jsonl(args.labels)}
    rows, missing = [], 0
    for s in read_jsonl(args.root / "segments.jsonl"):
        c = cleaned.get(s["segment_id"])
        if c is None or c.get("failed") or not c.get("label"):
            missing += 1
            continue
        rows.append({**s, "label": c["label"], "original_label": s["label"]})
    write_jsonl(args.out_root / "segments.jsonl", rows)
    print(f"CLEANED_VAL_ROOT|segments={len(rows)} left_out={missing}", flush=True)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
