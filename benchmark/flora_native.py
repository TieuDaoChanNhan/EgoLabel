"""FLORA (nvidia/Flora-Captioner) with its native input, on the gold segments of a prepared test set.

Native input = what NVIDIA's own pipeline builds: BEFORE / TARGET / AFTER blocks, 8 Hz sampling,
8-40 target frames, at most 64 frames, FLORA's own prompt and processor. This is a reference with a
different input, reported apart from the 5-frame protocol. Adapted from `outside_labelers/flora_native.py`.

NVIDIA's `batch_utils` (the non-weight files of nvidia/Flora-Captioner) does the planning, prompt,
processor, loading and generation. Only three things are replaced:

  1. Segmentation: the gold segments are given as the targets (FLORA's captioner never changes
     target boundaries, so this is its intended use).
  2. The 120 s / 7200-frame upload limit of the demo: an episode can be longer, and the plans only
     read frames near each target.
  3. generate() is wrapped to record the input size of each call; an incomplete output is scored as
     a failed label instead of stopping the run.

Profiles: `homer` episodes use the Human profile (fixed 2 s context on each side); every robot set
(WGO robot subsets, FineART) uses the single-view robot path, with the neighbouring gold segments
of the episode as context. FLORA's three-view path only covers YAM, Dex and Tianji camera layouts.
With --task-mode given, the episode task is passed as FLORA's optional episode instruction.

The weights are loaded by NVIDIA's loader at the revision pinned in its models.json, spread over
all visible GPUs (about 55 GB in bf16; 12 GB per GPU kept free).

Output: preds.jsonl in the format of benchmark.label (segment_id, label, failed, ...), so
benchmark.judge and benchmark.score treat it like every other labeler. Resumable: an episode is
redone unless all its segments are in --out.

    # CPU: build every model input, count tokens, no weights
    python -m benchmark.flora_native --root $W/data/fineart100 --out plan.jsonl --flora-dir $FLORA_CODE --plan-only
    # GPU (downloads the weights into $FLORA_MODEL_CACHE)
    python -m benchmark.flora_native --root $W/data/fineart100 --out preds.jsonl --flora-dir $FLORA_CODE --task-mode given
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from .common import append_jsonl, read_jsonl

TASK_MODES = ("given", "none")
ROBOT_PROFILE = "Robot actions"  # single-view robot path of caption_single
HUMAN_PROFILE = "Human"
HUMAN_SUBSETS = {"homer"}
CONTEXT_LIMIT = 32768  # FLORA's own limit on input + output tokens


def profile_for(subset: str) -> str:
    return HUMAN_PROFILE if subset in HUMAN_SUBSETS else ROBOT_PROFILE


def episodes_from(segments: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    eps: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for s in segments:
        eps[s["episode_id"]].append(s)
    for segs in eps.values():
        segs.sort(key=lambda s: (s["start_sec"], s["end_sec"]))
    return dict(eps)


def episodes_todo(eps: dict[str, list[dict[str, Any]]], done_rows: list[dict[str, Any]]) -> list[str]:
    """Episodes not fully written yet, in a fixed order."""
    done = {r["segment_id"] for r in done_rows}
    return [e for e in sorted(eps) if not all(s["segment_id"] in done for s in eps[e])]


def first_line(text: str) -> str:
    text = (text or "").strip()
    return text.splitlines()[0].strip() if text else ""


def gold_targets(segs: list[dict[str, Any]], duration_s: float) -> list[dict[str, float]]:
    return [{"start_s": max(0.0, float(s["start_sec"])), "end_s": min(float(s["end_sec"]), duration_s)} for s in segs]


def import_flora(flora_dir: Path):
    """Import NVIDIA's batch_utils (its bootstrap checks the vendor code hashes)."""
    sys.path.insert(0, str(flora_dir))
    from batch_utils import config, media, models, pipeline  # noqa: E402

    # (2) lift the demo upload limit; probe() reads these module globals.
    media.MAX_DURATION_S = 10**6
    media.MAX_FRAME_COUNT = 10**9
    return config, media, models, pipeline


def make_plan_session(models, flora_dir: Path):
    class PlanSession(models.Session):
        """No weights: the real processor, so every input is built exactly as on the GPU."""

        def load(self, kind):
            self.model, self.proc = None, models.processor(kind, flora_dir)
            return self.model, self.proc

    return PlanSession()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="output root of wgo_prepare or fineart_prepare")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--flora-dir", type=Path, required=True, help="non-weight files of nvidia/Flora-Captioner")
    ap.add_argument("--task-mode", default="given", choices=TASK_MODES,
                    help="given: pass the episode task as FLORA's episode instruction; none: omit it")
    ap.add_argument("--plan-only", action="store_true", help="CPU: build inputs, count tokens, no model")
    ap.add_argument("--subset", default=None)
    ap.add_argument("--episodes", type=int, default=0, help="first N episodes only (smoke test)")
    args = ap.parse_args()

    config, media, models, pipeline = import_flora(args.flora_dir)
    model_id = f"nvidia/Flora-Captioner@{config.MODELS['captioner']['revision'][:8]}"
    segments = read_jsonl(args.root / "segments.jsonl")
    if args.subset:
        segments = [s for s in segments if s["subset"] == args.subset]
    eps = episodes_from(segments)
    old = read_jsonl(args.out) if args.out.exists() else []
    todo = episodes_todo(eps, old)
    if args.episodes:
        todo = [e for e in sorted(eps)[: args.episodes] if e in todo]
    if old:  # drop rows of half-written episodes; they are redone
        keep = [r for r in old if r["episode_id"] not in set(todo)]
        if len(keep) != len(old):
            args.out.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in keep), encoding="utf-8")
    print(f"FLORA|mode={'plan' if args.plan_only else 'full'} task_mode={args.task_mode} episodes={len(eps)} "
          f"todo={len(todo)} model={model_id}", flush=True)

    # Record what reaches the model in each call (and, in plan-only mode, stand in for it).
    calls: list[dict[str, Any]] = []
    real_generate = pipeline.generate

    def generate(model, proc, inputs, budget):
        n = int(inputs["input_ids"].shape[1])
        rec = {"input_tokens": n, "budget": budget, "over_budget": n + budget > CONTEXT_LIMIT}
        if args.plan_only:
            calls.append(rec)
            return "PLAN_ONLY"
        try:
            text, rec["ok"] = real_generate(model, proc, inputs, budget), True
        except models.InputErrorForModel as exc:  # incomplete output: score as failed, keep going
            text, rec["ok"], rec["error"] = "", False, str(exc)
        calls.append(rec)
        return text

    pipeline.generate = generate
    session = make_plan_session(models, args.flora_dir) if args.plan_only else models.Session()

    t_all = time.time()
    try:
        for k, ep in enumerate(todo, 1):
            segs = eps[ep]
            subset = segs[0]["subset"]
            profile = profile_for(subset)
            video = media.probe((args.root / segs[0]["video"]).resolve(strict=True))
            task = str(segs[0].get("task") or "") if args.task_mode == "given" else ""
            calls.clear()
            t0 = time.time()
            rows, _audit = pipeline.caption_single({"main": video}, gold_targets(segs, video.duration_s),
                                                   profile, session, task, lambda *a, **kw: None)
            if len(rows) != len(segs):
                raise RuntimeError(f"{ep}: {len(rows)} captions for {len(segs)} segments")
            it = iter(calls)
            for s, r in zip(segs, rows, strict=True):
                status = r.get("status", "")
                call = next(it, {}) if status == "complete" else {}  # one generate() per captioned target, in order
                label = "" if args.plan_only else first_line(str(r.get("caption") or ""))
                append_jsonl(args.out, {
                    "segment_id": s["segment_id"], "episode_id": ep, "subset": subset, "profile": profile,
                    "label": label, "json_ok": False, "failed": not label and not args.plan_only,
                    "raw": str(r.get("caption") or "")[:500], "status": status,
                    "model": model_id, "prompt": "flora_native", "task_mode": args.task_mode,
                    **{f"call_{key}": v for key, v in call.items()},
                })
            print(f"FLORA|{k}/{len(todo)} {ep} segs={len(segs)} statuses={sorted({r.get('status') for r in rows})} "
                  f"{time.time() - t0:.1f}s", flush=True)
    finally:
        session.close()
    rows = read_jsonl(args.out) if args.out.exists() else []
    print(f"FLORA|done in {time.time() - t_all:.0f}s rows={len(rows)} failed={sum(r['failed'] for r in rows)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
