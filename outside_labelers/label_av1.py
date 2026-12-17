"""Run `benchmark.label` unchanged, except that AV1 videos are always decoded.

WGO-Bench's 25 galaxea episodes are AV1. Some OpenCV builds decode them; others (the
opencv-python wheels 4.12, 4.13 and 5.0 among them) open them but return no frames, so
`benchmark.label` would label all 123 galaxea segments as "no frames decoded" (scored as wrong).

Fix: only when OpenCV returns no frames, take the same frames another way. Frame choice is
benchmark.label's own (`sample_indices` over OpenCV's fps and frame count), resize and JPEG
encoding are the same OpenCV calls; only the decoding of those frame indices goes through PyAV
(dav1d). AV1 decoding is bit-exact by specification, so these are the frames an AV1-capable
OpenCV gives. H.264 videos (homer, robointer_droid) never reach the fallback.

    cd $EGO && $PY outside_labelers/label_av1.py --root $WGO --out preds.jsonl ...   (benchmark.label flags)
"""

from __future__ import annotations

import sys
from pathlib import Path

from benchmark import label as L

_original = L.segment_frames
FALLBACK_USED: set[str] = set()


def frames_by_index(video: Path, indices: list[int]) -> dict:
    """Decode the given frame indices (0-based decode order) as BGR arrays with PyAV."""
    import av

    want, out = set(indices), {}
    with av.open(str(video)) as c:
        for i, f in enumerate(c.decode(c.streams.video[0])):
            if i in want:
                out[i] = f.to_ndarray(format="bgr24")
            if i >= max(want):
                break
    return out


def segment_frames(video: Path, start_sec: float, end_sec: float, n: int, max_side: int, quality: int) -> list[bytes]:
    frames = _original(video, start_sec, end_sec, n, max_side, quality)
    if frames:
        return frames
    out = pyav_segment_frames(video, start_sec, end_sec, n, max_side, quality)
    if out:
        FALLBACK_USED.add(video.name)
    return out


def pyav_segment_frames(video: Path, start_sec: float, end_sec: float, n: int, max_side: int, quality: int) -> list[bytes]:
    import cv2

    cap = cv2.VideoCapture(str(video))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        nframes = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    idx = L.sample_indices(nframes, int(round(start_sec * fps)), int(round(end_sec * fps)), n)
    got = frames_by_index(video, idx)
    out = []
    for i in idx:  # same steps as benchmark.label.segment_frames after cap.read()
        frame = got.get(i)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        scale = max_side / max(h, w)
        if scale < 1.0:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
        if ok:
            out.append(buf.tobytes())
    return out


L.segment_frames = segment_frames

if __name__ == "__main__":
    sys.argv[0] = "benchmark.label"
    code = L.main()
    print(f"LABEL_AV1|PyAV fallback used for {len(FALLBACK_USED)} videos", file=sys.stderr)
    raise SystemExit(code)
