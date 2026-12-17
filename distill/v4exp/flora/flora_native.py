"""Flora-Captioner on the WGO-Bench gold segments, with Flora's native input.

Native input = what NVIDIA's own pipeline builds: BEFORE / TARGET / AFTER blocks, 8 Hz sampling,
8-40 target frames, at most 64 frames, Flora's own prompt and processor. This script calls NVIDIA's
`batch_utils` code (nvidia/Flora-Captioner, revision 95afc201) for planning, prompt, processor and
generation, and replaces only three things:

  1. TempSeg: the WGO gold segments are given as the target intervals (Flora's captioner never
     changes target boundaries, so this is its intended use).
  2. The 120 s / 7200-frame upload limit of the demo CLI: a HomER episode can be longer, and the
     plans only read frames near each target.
  3. --mode 4bit only: the loader, which reads the NF4 copy made by flora_to_nf4.py so it fits one
     24 GB GPU. For pipeline checks only; not comparable with full precision, not reported.
     --mode full uses NVIDIA's loader unchanged (80 GB GPU, downloads the 109 GB FP32 release).

Profiles: `homer` episodes use the Human profile (fixed 2 s context on each side); robot subsets
use the single-view robot path (context from the neighbouring gold segments of the episode).
The episode task is passed as Flora's optional episode instruction (--no-task to omit it).

Output: benchmark-format preds.jsonl (segment_id, label, json_ok, failed, raw), resumable by
episode, so `python -m benchmark.judge --preds ...` scores it like every other labeler.

    # CPU: build every model input, count tokens, no weights needed
    python flora_native.py --root $WGO --out $RUNS/flora_native/plan.jsonl --plan-only
    # 80 GB GPU, NVIDIA loader (downloads 109 GB into $FLORA_MODEL_CACHE)
    python flora_native.py --root $WGO --out $RUNS/flora_native/preds.jsonl --mode full
    # 24 GB GPU, 4-bit, checks only
    python flora_native.py --root $WGO --out $RUNS/flora_native_4bit/preds.jsonl --mode 4bit --weights $FLORA_4BIT
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_FLORA = Path(os.environ.get("FLORA_HF_DIR", os.environ.get("EXT", str(HERE / "work")) + "/vendor/flora_hf"))
ROBOT_PROFILE = "Robot actions"  # single-view robot path of caption_single
HUMAN_PROFILE = "Human"


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def import_flora(flora_dir: Path):
    """Import NVIDIA's batch_utils (its bootstrap checks the vendor code hashes)."""
    sys.path.insert(0, str(flora_dir))
    from batch_utils import media, models, pipeline  # noqa: E402

    # (2) lift the demo upload limit; probe() reads these module globals.
    media.MAX_DURATION_S = 10**6
    media.MAX_FRAME_COUNT = 10**9
    return media, models, pipeline


def episodes_from(segments: list[dict]) -> dict[str, list[dict]]:
    eps: dict[str, list[dict]] = defaultdict(list)
    for s in segments:
        eps[s["episode_id"]].append(s)
    for segs in eps.values():
        segs.sort(key=lambda s: (s["start_sec"], s["end_sec"]))
    return eps


def make_4bit_session(models, weights: Path, offload_embed: bool):
    class Session4bit(models.Session):
        """NVIDIA's Session with a 4-bit loader; everything after loading is unchanged."""

        def load(self, kind):
            import torch
            from transformers import AutoModelForImageTextToText
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5PreTrainedModel
            from production_gdn_fix import _keep_native_gdn_fp32
            from verify_gdn import verify

            if kind != "captioner":
                raise ValueError("only the captioner is used here")
            self.close()
            _keep_native_gdn_fp32(Qwen3_5PreTrainedModel)
            # Pre-quantized by flora_to_nf4.py: its config.json carries the bitsandbytes NF4 config.
            device_map = {"": 0}
            if offload_embed:
                device_map = {"model.language_model.embed_tokens": "cpu", "": 0}
            t0 = time.time()
            model = AutoModelForImageTextToText.from_pretrained(
                weights, local_files_only=True, dtype=torch.bfloat16,
                device_map=device_map, attn_implementation={"text_config": "sdpa", "vision_config": "sdpa"},
            )
            model.eval()
            gdn = verify(model, weights)  # A_log / dt_bias FP32 and bit-equal to the checkpoint
            models.runtime_event("model_ready_4bit", kind=kind, load_s=round(time.time() - t0, 1),
                                 gdn=gdn["status"], allocated_gib=round(torch.cuda.memory_allocated() / 1024**3, 2))
            self.model, self.proc = model, models.processor(kind, weights)
            return self.model, self.proc

    return Session4bit()


def make_plan_session(models, flora_dir: Path):
    class PlanSession(models.Session):
        """No weights: returns the real processor so every input is built exactly as on GPU."""

        def load(self, kind):
            self.model, self.proc = None, models.processor(kind, flora_dir)
            return self.model, self.proc

    return PlanSession()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="output root of benchmark.wgo_prepare")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mode", choices=["full", "4bit"], default="full")
    ap.add_argument("--plan-only", action="store_true", help="CPU: build inputs, count tokens, no model")
    ap.add_argument("--weights", type=Path, help="--mode 4bit: NF4 directory from flora_to_nf4.py")
    ap.add_argument("--offload-embed", action="store_true", help="4bit: keep embed_tokens on CPU (saves ~2.5 GB)")
    ap.add_argument("--flora-dir", type=Path, default=DEFAULT_FLORA, help="non-weight files of nvidia/Flora-Captioner")
    ap.add_argument("--no-task", action="store_true", help="do not pass the episode task")
    ap.add_argument("--subset", default=None)
    ap.add_argument("--episodes", type=int, default=0, help="first N episodes only (smoke test)")
    args = ap.parse_args()

    media, models, pipeline = import_flora(args.flora_dir)
    segments = read_jsonl(args.root / "segments.jsonl")
    if args.subset:
        segments = [s for s in segments if s["subset"] == args.subset]
    eps = episodes_from(segments)
    order = sorted(eps)
    if args.episodes:
        order = order[: args.episodes]
    done_eps = {r["episode_id"] for r in read_jsonl(args.out)}
    todo = [e for e in order if e not in done_eps]
    print(f"FLORA|mode={'plan' if args.plan_only else args.mode} episodes={len(order)} done={len(done_eps)} todo={len(todo)}", flush=True)

    # Record what reaches the model for each call (and, in plan-only mode, stand in for it).
    calls: list[dict] = []
    real_generate = pipeline.generate

    def generate(model, proc, inputs, budget):
        n = int(inputs["input_ids"].shape[1])
        frames = int(inputs["pixel_values_videos"].shape[0]) if "pixel_values_videos" in inputs else 0
        rec = {"input_tokens": n, "video_patches": frames, "budget": budget, "over_budget": n + budget > 32768}
        if args.plan_only:
            calls.append(rec)
            return "PLAN_ONLY"
        try:
            text = real_generate(model, proc, inputs, budget)
            rec["ok"] = True
        except models.InputErrorForModel as exc:  # incomplete output: keep going, score as failed
            text, rec["ok"], rec["error"] = "", False, str(exc)
        calls.append(rec)
        return text

    pipeline.generate = generate

    if args.plan_only:
        session = make_plan_session(models, args.flora_dir)
    elif args.mode == "4bit":
        if not args.weights:
            ap.error("--mode 4bit needs --weights (see flora_to_nf4.py)")
        session = make_4bit_session(models, args.weights, args.offload_embed)
    else:
        session = models.Session()

    t_all = time.time()
    try:
        for k, ep in enumerate(todo, 1):
            segs = eps[ep]
            subset = segs[0]["subset"]
            profile = HUMAN_PROFILE if subset == "homer" else ROBOT_PROFILE
            video = media.probe((args.root / segs[0]["video"]).resolve(strict=True))
            videos = {"main": video}
            gold = [{"start_s": float(s["start_sec"]), "end_s": min(float(s["end_sec"]), video.duration_s)} for s in segs]
            task = "" if args.no_task else str(segs[0].get("task") or "")
            calls.clear()
            t0 = time.time()
            rows, _audit = pipeline.caption_single(videos, gold, profile, session, task, lambda *a, **k: None)
            if len(rows) != len(segs):
                raise RuntimeError(f"{ep}: {len(rows)} captions for {len(segs)} segments")
            it = iter(calls)
            for s, r in zip(segs, rows, strict=True):
                status = r.get("status", "")
                call = next(it, {}) if status == "complete" else {}  # one generate() per captioned segment, in order
                raw = str(r.get("caption") or "").strip()
                caption = "" if args.plan_only or not raw else raw.splitlines()[0].strip()
                append_jsonl(args.out, {
                    "segment_id": s["segment_id"], "episode_id": ep, "subset": subset, "profile": profile,
                    "label": caption, "json_ok": False, "failed": not caption and not args.plan_only,
                    "raw": str(r.get("caption") or "")[:500], "status": status,
                    "duration_s": round(video.duration_s, 2), "fps": float(video.rate),
                    "with_task": bool(task), "model": "nvidia/Flora-Captioner@95afc201",
                    "mode": "plan" if args.plan_only else args.mode, **{f"call_{key}": v for key, v in call.items()},
                })
            print(f"FLORA|{k}/{len(todo)} {ep} segs={len(segs)} statuses={sorted({r.get('status') for r in rows})} "
                  f"{time.time() - t0:.1f}s", flush=True)
    finally:
        session.close()
    print(f"FLORA|done in {time.time() - t_all:.0f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
