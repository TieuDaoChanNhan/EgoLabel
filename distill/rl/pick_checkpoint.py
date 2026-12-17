"""Choose the GRPO checkpoint to test, from validation only (rule fixed before training).

Highest average over sources against the original references; checkpoints within 0.5 points of
it are separated by the average against the cleaned references. Prints the chosen step.

    python distill/rl/pick_checkpoint.py --gr work/grpo/4b --run cleaned12k_ds_s0 --steps 80 160 240
"""
import argparse
import json
import sys
from pathlib import Path


def avg(gr, folder, run, step):
    return json.loads((Path(gr) / folder / f"score_grpo_{run}_{step}.json").read_text())["subset_avg"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gr", required=True, help="folder with val/ and val_cleaned/")
    ap.add_argument("--run", required=True)
    ap.add_argument("--steps", nargs="+", required=True)
    args = ap.parse_args()
    try:
        orig = {s: avg(args.gr, "val", args.run, s) for s in args.steps}
        near = [s for s in args.steps if max(orig.values()) - orig[s] < 0.005]
        best = max(near, key=lambda s: avg(args.gr, "val_cleaned", args.run, s))
    except FileNotFoundError as e:
        sys.exit(f"missing validation score ({e.filename}); run STAGE=eval first")
    for s in args.steps:
        print(f"step {s}: original {100 * orig[s]:.1f}, cleaned {100 * avg(args.gr, 'val_cleaned', args.run, s):.1f}",
              file=sys.stderr)
    print(best)


if __name__ == "__main__":
    main()
