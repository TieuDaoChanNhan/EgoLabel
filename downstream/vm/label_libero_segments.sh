#!/usr/bin/env bash
# Label every LIBERO demonstration per gripper segment and join the segment labels into one instruction.
#   W=$HOME/bench ADAPTER=<adapter dir> NAME=<served name> SEGX=<export-segments dir> OUT=<dir> \
#     bash downstream/vm/label_libero_segments.sh
# SEGX comes from `libero_rlds.py export-segments`. For each mode (notask: task line "not given"; task: the
# demonstration's own sentence) it labels every segment, joins the labels of an episode in time order with
# ", then " (a label equal to the one before it is dropped), and judges the joined label against the
# original sentence. Writes, per mode, $OUT/<mode>/:
# seg_preds.jsonl (segment labels), labels.jsonl (input of `libero_rlds.py write`), ep/segments.jsonl and
# ep/preds.jsonl (one row per demonstration, for the judge) and judged.jsonl.
set -uo pipefail
W="${W:?}"; A="${ADAPTER:?}"; M="${NAME:?}"; X="${SEGX:?}"; R="${OUT:?}"
BASE=Qwen/Qwen3-VL-4B-Instruct; REV=ebb281ec70b05090aa6165b016eac8ec08e71b17
PY=$W/.venv/bin/python; V=$W/.venv-vllm/bin/vllm; cd "$W/repo"
up() { for _ in $(seq 120); do sleep 10; curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && return 0; done; return 1; }
stop() { kill "$SPID" 2>/dev/null; pkill -P "$SPID" 2>/dev/null; sleep 20; }

for mode in notask task; do
  mkdir -p "$R/$mode"
  $PY - "$X" "$R/$mode" "$mode" <<'P'
import json, sys, pathlib
x, r, mode = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), sys.argv[3]
rows = [json.loads(l) for l in open(x / "segments.jsonl")]
(r / "segments.jsonl").write_text("".join(json.dumps({"segment_id": f"{s['episode_id']}__{s['k']}", "video": "",
    "start_sec": 0, "end_sec": 0, "task": s["instruction"] if mode == "task" else "not given",
    "label": s["instruction"], "subset": "libero_goal"}) + "\n" for s in rows))
print("SEG|", mode, "segments", len(rows))
P
done

nohup $V serve $BASE --revision $REV --host 127.0.0.1 --port 8000 --enable-lora --max-lora-rank 16 \
  --lora-modules "$M=$A" --max-model-len 16384 --limit-mm-per-prompt '{"image": 8}' --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 > "$R/vllm-label.log" 2>&1 &
SPID=$!
up 8000 || { echo "SEG|label server failed"; exit 1; }
for mode in notask task; do
  tm=none; [ $mode = task ] && tm=given
  for _ in 1 2 3; do $PY -m benchmark.label --root "$R/$mode" --out "$R/$mode/seg_preds.jsonl" --model "$M" \
      --frames-root "$X/frames" --task-mode $tm && break; done
done
stop

for mode in notask task; do
  $PY - "$X" "$R/$mode" <<'P'
import json, sys, pathlib, collections
x, r = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
segs = [json.loads(l) for l in open(x / "segments.jsonl")]
p = {q["segment_id"]: q for q in map(json.loads, open(r / "seg_preds.jsonl"))}
by = collections.defaultdict(list)
for s in segs:
    by[s["episode_id"]].append(s)
eps, preds, labels, failed = [], [], [], 0
for eid, ss in by.items():
    ss.sort(key=lambda s: s["k"])
    parts = [p.get(f"{eid}__{s['k']}", {}).get("label", "").strip().rstrip(".") for s in ss]
    if not all(parts):
        failed += 1
        continue
    kept = [q for i, q in enumerate(parts) if i == 0 or q.lower() != parts[i - 1].lower()]  # drop a repeat of the previous label
    joined = ", then ".join(kept)
    eps.append({"segment_id": eid, "video": "", "start_sec": 0, "end_sec": 0, "task": "not given",
                "label": ss[0]["instruction"], "subset": "libero_goal"})
    preds.append({"segment_id": eid, "label": joined, "json_ok": True, "failed": False, "n_segments": len(ss)})
    labels.append({"episode_id": eid, "instruction": joined})
(r / "ep").mkdir(exist_ok=True)
for name, rows in (("ep/segments.jsonl", eps), ("ep/preds.jsonl", preds), ("labels.jsonl", labels)):
    (r / name).write_text("".join(json.dumps(o) + "\n" for o in rows))
print("SEG|", r.name, "episodes", len(labels), "with a failed segment", failed)
P
done

nohup $V serve $W/models/Qwen3-32B-AWQ --served-model-name Qwen/Qwen3-32B-AWQ --host 127.0.0.1 --port 8001 \
  --max-model-len 4096 --max-num-seqs 64 --gpu-memory-utilization 0.90 > "$R/vllm-judge.log" 2>&1 &
SPID=$!
up 8001 || { echo "SEG|judge server failed"; exit 1; }
for mode in notask task; do
  $PY -m benchmark.judge --root "$R/$mode/ep" --preds "$R/$mode/ep/preds.jsonl" \
    --out "$R/$mode/judged.jsonl" --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ \
    --cache "$W/runs/judge_cache.jsonl" 2>&1 | tail -2
done
stop
echo "SEG|done"
