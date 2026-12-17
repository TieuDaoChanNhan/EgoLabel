#!/usr/bin/env bash
# After all frames.sh jobs: keep only segments whose 5 frames were extracted, and write the final
# splits used by every later stage. train.jsonl is the first ORDER_MAX rows of the pool (default
# 12000); train_pool.jsonl keeps every pool row with frames, for a later extension.
source "$(dirname "$0")/common.sh"
ORDER_MAX=${ORDER_MAX:-12000}
cd "$REPO"
sync_down data/splits
sync_down data/manifests
$PY - "$W/data" "$ORDER_MAX" <<'PYEOF'
import json, sys
from pathlib import Path
data, order_max = Path(sys.argv[1]), int(sys.argv[2])
ok = set()
for m in (data / "manifests").glob("frames_*.jsonl"):
    for line in m.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if r["ok"]:
                ok.add(r["segment_id"])
out = data / "final"
out.mkdir(exist_ok=True)
summary = {}
for name in ["train", "val_hdepic", "val_robointer", "val_galaxea", "test_hdepic"]:
    src = data / "splits" / f"{name}.jsonl"
    if not src.exists():
        continue
    rows = [json.loads(l) for l in src.read_text().splitlines() if l.strip()]
    if name == "train":
        # The whole pool with frames, for a later extension (12k -> 24k -> 40k along `order`).
        pool = [r for r in rows if r["segment_id"] in ok]
        (out / "train_pool.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pool))
        summary["train_pool"] = {"rows": len(rows), "kept": len(pool)}
        rows = [r for r in rows if int(r["order"]) < order_max]
    kept = [r for r in rows if r["segment_id"] in ok]
    (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in kept))
    by = {}
    for r in kept:
        by[r["source"]] = by.get(r["source"], 0) + 1
    summary[name] = {"rows": len(rows), "kept": len(kept), "dropped": len(rows) - len(kept), "by_source": by}
(out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PYEOF
sync_up "$W/data/final"
echo "FINALIZE|done"
