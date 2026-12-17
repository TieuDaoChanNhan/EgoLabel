"""Mark labels whose segment has fewer than 5 cached frames as failed (so training/GRPO skip them)."""
import json, os, sys
V = os.path.expanduser("~/v4"); FR = V + "/frames"
for rel in ["data/labels/sft/labels.jsonl", "data/labels/grpo/labels.jsonl", "data/labels/rewrite8k/labels.jsonl"]:
    p = f"{V}/{rel}"
    if not os.path.exists(p): continue
    rows = [json.loads(l) for l in open(p) if l.strip()]; bad = 0
    for r in rows:
        if r.get("failed"): continue
        if not all(os.path.isfile(f"{FR}/{r['segment_id']}/{i}.jpg") for i in range(5)):
            r["failed"] = True; r["label"] = ""; bad += 1
    open(p + ".tmp", "w").write("".join(json.dumps(r) + "\n" for r in rows)); os.replace(p + ".tmp", p)
    print(f"FIX|{rel}: {bad} of {len(rows)} without 5 frames marked failed", flush=True)
