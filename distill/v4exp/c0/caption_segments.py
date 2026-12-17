"""Label given segments with an open VLM: 5 frames per segment plus the episode task."""
import base64, json, re, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from subtask_eval.common import chat

C = Path.home() / "c0"
src, dst, url, model = sys.argv[1:5]
meta = {}
for line in open(C / "wgo" / "segments.jsonl"):
    r = json.loads(line)
    meta[r["episode_id"]] = (r["video"], r.get("task", ""))

def frames(video, a, b, n=5):
    cap = cv2.VideoCapture(str(C / "wgo" / video))
    out = []
    for k in range(n):
        cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * (a + (b - a) * (k + 0.5) / n))
        ok, img = cap.read()
        if not ok:
            continue
        h, w = img.shape[:2]
        s = 640 / max(h, w)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)))
        out.append(base64.b64encode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])[1]).decode())
    cap.release()
    return out

def label(job):
    video, task, seg = job
    content = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + f}} for f in frames(video, seg["start_sec"], seg["end_sec"])]
    content.append({"type": "text", "text": "These frames are one step of a manipulation video, in time order. Episode task (context only): "
                    f"{task}\nName the step as a short instruction: action, object, and where it goes. Reply with ONLY JSON: {{\"label\": \"...\"}}."})
    try:
        t = chat(url, model, [{"role": "user", "content": content}], max_tokens=64)["text"]
        m = re.search(r'"label"\s*:\s*"((?:[^"\\]|\\.)*)"', t)
        seg["label"] = m.group(1) if m else t.strip()[:200]
    except Exception as e:
        print("caption failed", e, flush=True)

rows = [json.loads(l) for l in open(src)]
jobs = [(meta[r["episode_id"]][0], meta[r["episode_id"]][1], s) for r in rows for s in r["segments"]]
with ThreadPoolExecutor(8) as ex:
    list(ex.map(label, jobs))
Path(dst).write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"CAPTION|{len(jobs)} segments", flush=True)
