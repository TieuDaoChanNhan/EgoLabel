"""Label every gold segment with a VLM served behind an OpenAI-compatible endpoint (e.g. vLLM).

    python -m benchmark.label --root ../data/wgo --out runs/qwen3vl8b/preds.jsonl \
        --base-url http://127.0.0.1:8000/v1 --model Qwen/Qwen3-VL-8B-Instruct [--subset homer]

The model sees only the frames of the segment and the episode task, never the gold label.
Output rows: segment_id, label, json_ok, failed, raw. Reruns skip segment_ids already labeled in --out
and retry failed ones; an --out file made with another model or prompt is refused. Exits with 1 if a
segment could not be labeled because its frames or the request failed (an empty reply does not count).

Prompt `egoant_raw` reproduces EgoANT's fixed-boundary "raw" setting (5 frames, longest side
640 px, JPEG quality 85), adapted from scripts/wgo_bench/label_gold_segments.py (MIT).
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from .common import append_jsonl, chat, parse_label, read_jsonl, write_jsonl

PROMPTS: dict[str, dict[str, str]] = {
    "egoant_raw": {
        "system": (
            "You label egocentric manipulation subtasks. "
            "Describe the completed manipulation event in one short imperative phrase. "
            "Include the main object and destination/target when visible. "
            'Do not narrate the actor. Reply with ONLY JSON: {"label": "..."}.'
        ),
        "user": (
            "I will send ordered raw frames sampled uniformly from one gold segment. "
            "Label the CURRENT segment only.\n"
            "Episode task (context only): {task}\n"
            "Label the CURRENT segment only."
        ),
    },
}


def sample_indices(nframes: int, start_f: int, end_f: int, n: int) -> list[int]:
    """n frame indices spread evenly from start_f to end_f inclusive, clipped to the video."""
    s = max(0, min(nframes - 1, start_f))
    e = max(s, min(nframes - 1, end_f))
    if n <= 1:
        return [s]
    return [int(round(s + (e - s) * i / (n - 1))) for i in range(n)]


def pyav_frames(video: Path, indices: list[int]) -> list[Any]:
    """The same frames decoded with PyAV. Some OpenCV builds open AV1 videos (the galaxea subset)
    but decode no frame from them."""
    import av

    got = {}
    with av.open(str(video)) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in indices:
                got[i] = frame.to_ndarray(format="bgr24")
            if i >= max(indices):
                break
    return [got[i] for i in indices if i in got]


def segment_frames(video: Path, start_sec: float, end_sec: float, n: int, max_side: int, quality: int) -> list[bytes]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video.name}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        out = []
        indices = sample_indices(nframes, int(round(start_sec * fps)), int(round(end_sec * fps)), n)
        frames = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
        if not frames:
            frames = pyav_frames(video, indices)
        for frame in frames:
            h, w = frame.shape[:2]
            scale = max_side / max(h, w)
            if scale < 1.0:
                frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if ok:
                out.append(buf.tobytes())
        return out
    finally:
        cap.release()


def cached_frames(frames_root: Path, segment_id: str, n: int) -> list[bytes]:
    """Frames already extracted with `segment_frames` and stored as <frames_root>/<segment_id>/<i>.jpg
    (i = 0..n-1). Returns [] unless exactly n frames are present, so a partial cache counts as failed."""
    seg_dir = frames_root / segment_id
    paths = [seg_dir / f"{i}.jpg" for i in range(n)]
    if not all(p.is_file() for p in paths):
        return []
    return [p.read_bytes() for p in paths]


def build_messages(prompt: str, task: str, frames: list[bytes]) -> list[dict[str, Any]]:
    p = PROMPTS[prompt]
    content: list[dict[str, Any]] = [{"type": "text", "text": p["user"].format(task=task)}]
    for b in frames:
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode("ascii")}})
    return [{"role": "system", "content": p["system"]}, {"role": "user", "content": content}]


NO_TASK = "not given"
TASK_MODES = ("given", "none")


def model_input(segment: dict[str, Any], task_mode: str = "given") -> dict[str, Any]:
    """The only fields the labeler may use. The gold label is dropped here; with task_mode "none" the
    episode task is replaced by "not given", the wording used when a labeler is trained with task dropout."""
    if task_mode not in TASK_MODES:
        raise ValueError(f"task_mode must be one of {TASK_MODES}")
    row = {k: segment[k] for k in ("segment_id", "video", "start_sec", "end_sec", "task")}
    if task_mode == "none":
        row["task"] = NO_TASK
    return row


def label_one(seg: dict[str, Any], root: Path, args: argparse.Namespace) -> dict[str, Any]:
    seg = model_input(seg, getattr(args, "task_mode", "given"))
    if getattr(args, "frames_root", None):
        frames = cached_frames(args.frames_root, seg["segment_id"], args.frames)
    else:
        frames = segment_frames(root / seg["video"], seg["start_sec"], seg["end_sec"], args.frames, args.max_side, args.quality)
    if not frames:
        return {"segment_id": seg["segment_id"], "label": "", "json_ok": False, "failed": True, "error": True,
                "raw": "no frames decoded"}
    try:
        reply = chat(args.base_url, args.model, build_messages(args.prompt, seg["task"], frames),
                     api_key=args.api_key, max_tokens=256, timeout=args.timeout, retries=args.retries)
    except RuntimeError as exc:
        return {"segment_id": seg["segment_id"], "label": "", "json_ok": False, "failed": True, "error": True,
                "raw": str(exc)}
    label, json_ok = parse_label(reply["text"])
    if reply.get("from_reasoning") and not json_ok:
        label = ""  # no answer, only a piece of the reasoning
    return {"segment_id": seg["segment_id"], "label": label, "json_ok": json_ok, "failed": not label,
            "raw": reply["text"][:500]}


def resume_rows(rows: list[dict[str, Any]], model: str, prompt: str, task_mode: str = "given") -> list[dict[str, Any]]:
    """Rows of an earlier run to keep: those not failed. Refuses rows of another model, prompt or task mode
    (rows written before task modes existed count as "given")."""
    for r in rows:
        have = (r.get("model", model), r.get("prompt", prompt), r.get("task_mode", "given"))
        if have != (model, prompt, task_mode):
            raise SystemExit(f"--out holds labels of model={have[0]} prompt={have[1]} task_mode={have[2]}, "
                             f"not of model={model} prompt={prompt} task_mode={task_mode}; use another --out")
    return [r for r in rows if not r.get("failed")]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, required=True, help="output root of wgo_prepare")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--prompt", default="egoant_raw", choices=sorted(PROMPTS))
    ap.add_argument("--frames", type=int, default=5)
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--task-mode", default="given", choices=TASK_MODES,
                    help='"none": the labeler sees "Episode task (context only): not given" instead of the task')
    ap.add_argument("--subset", default=None, help="e.g. homer; default all subsets")
    ap.add_argument("--limit", type=int, default=0, help="first N segments only (smoke test)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=300)
    ap.add_argument("--retries", type=int, default=3)
    ap.add_argument("--frames-root", type=Path, default=None,
                    help="read the frames of each segment from <frames-root>/<segment_id>/<i>.jpg, extracted "
                         "beforehand with the same sampling, instead of decoding the video")
    args = ap.parse_args()

    segments = read_jsonl(args.root / "segments.jsonl")
    if args.subset:
        segments = [s for s in segments if s["subset"] == args.subset]
    if args.limit:
        segments = segments[: args.limit]
    old = read_jsonl(args.out)
    kept = resume_rows(old, args.model, args.prompt, args.task_mode)
    if len(kept) < len(old):
        write_jsonl(args.out, kept)
    done = {r["segment_id"] for r in kept}
    todo = [s for s in segments if s["segment_id"] not in done]
    print(f"LABEL|segments={len(segments)} done={len(done)} todo={len(todo)} model={args.model} prompt={args.prompt} "
          f"task_mode={args.task_mode}", flush=True)

    failed = errors = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = [ex.submit(label_one, s, args.root, args) for s in todo]
        for i, fut in enumerate(as_completed(futures), 1):
            row = fut.result()
            row.update(model=args.model, prompt=args.prompt, task_mode=args.task_mode)
            append_jsonl(args.out, row)
            failed += row["failed"]
            errors += bool(row.get("error"))
            if i % 50 == 0 or i == len(todo):
                print(f"LABEL|{i}/{len(todo)} failed={failed}", flush=True)
    if errors:
        print(f"LABEL|{errors} segments have no frames or no reply; run the same command again to retry them", flush=True)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
