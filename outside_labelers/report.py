"""Score every labeler on WGO-Bench and write the comparison report (CPU only).

Uses benchmark.score and benchmark.compare unchanged (episode bootstrap, paired bootstrap). References
are committed verdicts (same judge, same 743 gold segments):
  - origin/distill-v2 distill/results     our 4B: selected model (SFT cleaned 12k + GRPO) and SFT only
  - benchmark/results/zeroshot-v1         Qwen3.6-27B bf16 and Qwen3-VL-8B, zero-shot
  - benchmark/results/zeroshot-flora      Flora, 5 frames + egoant_raw prompt
New runs are read from $RUNS/<name>/judged.jsonl when present (<tag> = qwen36-27b, or qwen36-27b-awq):
  - lerobot_annotate_<tag>                lerobot-annotate (own cuts) + overlap matching
  - zs_<tag>                              same VLM, per gold segment (benchmark protocol)
  - flora_native_full / flora_native_4bit Flora with its native input
  - calib/judged_zeroshot-v1_qwen36.jsonl zeroshot-v1 Qwen3.6-27B labels re-judged here (judge check)
4-bit runs (awq, flora_native_4bit) are listed as not comparable and left out of the comparisons.

    python report.py   # writes $RUNS/REPORT.md and $RUNS/report.json
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EGO = Path(os.environ.get("EGO", HERE.parent))
EXT = Path(os.environ.get("EXT", HERE / "work"))
WGO, RUNS = EXT / "wgo", EXT / "runs"
REF = RUNS / "ref"
B = EGO / "benchmark" / "results"

DISTILL = {"ours_4b": "distill/results/grpo/wgo/judged_grpo_cleaned12k_ds_s0_240.jsonl",
           "ours_4b_sft": "distill/results/wgo/judged_cleaned_s0_12000.jsonl"}
TAGS = {"qwen36-27b": "bf16", "qwen36-27b-awq": "4-bit, not comparable"}
FULL = "qwen36-27b"
GOLD_CUTS = "5 frames, gold cuts"
LABELERS = [  # key, label, input, judged file, preds file (optional)
    ("ours_4b", "Ours 4B (distill-v2 selected)", GOLD_CUTS, REF / "ours_4b.judged.jsonl", None),
    ("ours_4b_sft", "Ours 4B (distill-v2 SFT only)", GOLD_CUTS, REF / "ours_4b_sft.judged.jsonl", None),
    ("qwen36_ref", "Qwen3.6-27B zero-shot (bf16, zeroshot-v1)", GOLD_CUTS, B / "zeroshot-v1/zs-qwen36-27b/judged.jsonl", None),
    *[(f"zs_{t}", f"Qwen3.6-27B zero-shot ({q}, here)", GOLD_CUTS, RUNS / f"zs_{t}/judged.jsonl", RUNS / f"zs_{t}/preds.jsonl")
      for t, q in TAGS.items()],
    ("qwen3vl8b", "Qwen3-VL-8B zero-shot", GOLD_CUTS, B / "zeroshot-v1/zs-qwen3vl8b/judged.jsonl", None),
    ("flora_ref", "Flora (zeroshot-flora)", "5 frames, gold cuts, egoant_raw prompt", B / "zeroshot-flora/judged.jsonl", None),
    *[(f"flora_native_{m}", f"Flora native ({q})", "BEFORE/TARGET/AFTER <=64 frames, gold cuts",
       RUNS / f"flora_native_{m}/judged.jsonl", RUNS / f"flora_native_{m}/preds.jsonl")
      for m, q in (("full", "full precision"), ("4bit", "4-bit, not comparable"))],
    *[(f"lerobot_annotate_{t}", f"lerobot-annotate (Qwen3.6-27B {q})", "whole episode, own cuts",
       RUNS / f"lerobot_annotate_{t}/judged.jsonl", RUNS / f"lerobot_annotate_{t}/preds.jsonl") for t, q in TAGS.items()],
]
PAIRS = [  # (a, b, question)
    (f"lerobot_annotate_{FULL}", f"zs_{FULL}", "pipeline effect, same VLM: own cuts + contact sheets vs gold cuts"),
    ("ours_4b", f"lerobot_annotate_{FULL}", "ours vs lerobot-annotate"),
    (f"zs_{FULL}", "qwen36_ref", "setup check: this server vs zeroshot-v1"),
    ("flora_native_full", "flora_ref", "Flora: native input vs 5-frame input"),
    ("ours_4b", "flora_native_full", "ours vs Flora native"),
]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()] if p.exists() else []


def bench(*args: str) -> None:
    subprocess.run([sys.executable, "-m", *args], cwd=EGO, check=True, capture_output=True, text=True)


def pct(x: float) -> str:
    return f"{100 * x:.1f}"


def ci(c: list[float]) -> str:
    return f"[{pct(c[0])}, {pct(c[1])}]"


def cut_split(preds: Path, judged: Path, base: Path) -> list[str]:
    """lerobot-annotate accuracy by how well its matched span fits the gold segment, next to the
    same VLM on the same segments with gold cuts (pooled accuracy)."""
    iou = {r["segment_id"]: r["iou"] or 0 for r in read_jsonl(preds)}
    a = {r["id"]: r["match"] for r in read_jsonl(judged)}
    b = {r["id"]: r["match"] for r in read_jsonl(base)}
    rows = ["| Span IoU with gold | Segments | lerobot-annotate | Same VLM, gold cuts | Difference |", "|---|---|---|---|---|"]
    for lo, hi, name in ((0.7, 2, ">= 0.7"), (0.5, 0.7, "0.5-0.7"), (0.3, 0.5, "0.3-0.5"), (-1, 0.3, "< 0.3")):
        ids = [s for s in a if s in b and lo <= iou.get(s, 0) < hi]
        if ids:
            pa, pb = sum(a[s] for s in ids) / len(ids), sum(b[s] for s in ids) / len(ids)
            rows.append(f"| {name} | {len(ids)} | {100 * pa:.1f} | {100 * pb:.1f} | {100 * (pa - pb):+.1f} |")
    return rows


def main() -> int:
    REF.mkdir(parents=True, exist_ok=True)
    for key, path in DISTILL.items():  # our adapters' committed verdicts live on the distill-v2 branch
        out = REF / f"{key}.judged.jsonl"
        if not out.exists():
            out.write_text(subprocess.run(["git", "show", f"origin/distill-v2:{path}"], cwd=EGO, check=True,
                                          capture_output=True, text=True).stdout)

    (RUNS / "scores").mkdir(parents=True, exist_ok=True)
    scores, avail = {}, {}
    for key, name, inp, judged, preds in LABELERS:
        if not judged.exists():
            continue
        out = RUNS / "scores" / f"{key}.json"
        args = ["benchmark.score", "--root", str(WGO), "--judged", str(judged), "--out", str(out)]
        if preds and preds.exists():
            args += ["--preds", str(preds)]
        bench(*args)
        scores[key] = json.loads(out.read_text())
        avail[key] = (name, inp, judged)

    comps = []
    for a, b, q in PAIRS:
        if a in avail and b in avail:
            out = RUNS / "scores" / f"cmp_{a}__{b}.json"
            bench("benchmark.compare", "--root", str(WGO), "--a", str(avail[a][2]), "--b", str(avail[b][2]), "--out", str(out))
            comps.append((a, b, q, json.loads(out.read_text())))

    lines = ["# Outside labelers on WGO-Bench", "",
             "Same 743 gold segments, same open judge (Qwen3-32B-AWQ), same scoring as `benchmark/`. "
             "Accuracy in %, 95% episode-bootstrap intervals.", "",
             "| Labeler | Input | Subset avg. (main) | Pooled | HomER | DROID | Galaxea | Unjudged |",
             "|---|---|---|---|---|---|---|---|"]
    for key, (name, inp, _) in avail.items():
        s = scores[key]
        ps = s["per_subset"]
        lines.append(f"| {name} | {inp} | **{pct(s['subset_avg'])}** {ci(s['subset_avg_ci95'])} | {pct(s['pooled'])} | "
                     f"{pct(ps['homer']['acc'])} | {pct(ps['robointer_droid']['acc'])} | {pct(ps['galaxea']['acc'])} | {s['unjudged']} |")
    if comps:
        lines += ["", "## Paired comparisons (subset average)", "",
                  "| A − B | Question | Difference | 95% interval | Clear? |", "|---|---|---|---|---|"]
        for a, b, q, c in comps:
            bs = c["bootstrap"]["subset_avg"]
            lines.append(f"| {avail[a][0]} − {avail[b][0]} | {q} | {100 * c['diff_subset_avg']:+.1f} | "
                         f"[{100 * bs['ci95'][0]:+.1f}, {100 * bs['ci95'][1]:+.1f}] | {'yes' if bs['clear'] else 'no'} |")
    for t, q in TAGS.items():
        run = RUNS / f"lerobot_annotate_{t}"
        if not (run / "boundaries.json").exists():
            continue
        lines += ["", f"## lerobot-annotate (Qwen3.6-27B {q}): its own cuts vs the gold cuts", "",
                  "| Subset | Gold segs | Its segs | Mean IoU | Gold covered | Boundary F1 @0.5 s | @1 s | @2 s |",
                  "|---|---|---|---|---|---|---|---|"]
        for sub, r in json.loads((run / "boundaries.json").read_text()).items():
            lines.append(f"| {sub} | {r['gold_segments']} | {r['pred_segments']} | {r['mean_iou']:.2f} | {r['mean_gold_covered']:.2f} | "
                         f"{r['boundary_f1@0.5s']:.2f} | {r['boundary_f1@1.0s']:.2f} | {r['boundary_f1@2.0s']:.2f} |")
        lines += ["", "Ceiling with perfect answers (tests/run_oracle.sh): boundary F1 0.93 HomER / 0.90 DROID / "
                      "0.97 Galaxea, because the tool always cuts at its 30 s window edges."]
        if (run / "judged.jsonl").exists() and (RUNS / f"zs_{t}/judged.jsonl").exists():
            lines += [""] + cut_split(run / "preds.jsonl", run / "judged.jsonl", RUNS / f"zs_{t}/judged.jsonl")
    calib = RUNS / "calib" / "judged_zeroshot-v1_qwen36.jsonl"
    if calib.exists():
        mine = {r["id"]: r["match"] for r in read_jsonl(calib)}
        ref = {r["id"]: r["match"] for r in read_jsonl(B / "zeroshot-v1/zs-qwen36-27b/judged.jsonl")}
        both = [k for k in mine if k in ref]
        agree = sum(mine[k] == ref[k] for k in both)
        lines += ["", f"Judge check: the zeroshot-v1 Qwen3.6-27B labels re-judged here agree with the committed verdicts on "
                      f"{agree}/{len(both)} segments ({100 * agree / max(1, len(both)):.1f}%)."]
    (RUNS / "REPORT.md").write_text("\n".join(lines) + "\n")
    (RUNS / "report.json").write_text(json.dumps({"scores": scores, "comparisons": [
        {"a": a, "b": b, "question": q, **c} for a, b, q, c in comps]}, indent=1))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
