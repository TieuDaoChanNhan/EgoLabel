#!/usr/bin/env bash
# Label every exported LIBERO demonstration with our labeler, on a GPU VM that has the benchmark
# environment (benchmark/vm/setup.sh) and the 32B judge weights.
#   W=$HOME/bench ADAPTER=<adapter dir> NAME=<served name> EXPORT=<libero_rlds.py export dir> OUT=<dir> \
#     [TASK=1] bash downstream/vm/label_libero.sh
# Without TASK the labeler sees the task line "not given"; with TASK=1 it sees the dataset's sentence of the
# demonstration (the task name) and rewrites it to fit the frames.
# Writes $OUT/segments.jsonl (one row per demonstration, the original instruction as the reference label), $OUT/preds.jsonl, $OUT/labels.jsonl (input of `libero_rlds.py write`) and, with JUDGE=1,
# $OUT/judged.jsonl (labels judged against the original instructions).
set -uo pipefail
W="${W:?}"; A="${ADAPTER:?}"; M="${NAME:?}"; X="${EXPORT:?}"; R="${OUT:?}"; mkdir -p "$R"
BASE=Qwen/Qwen3-VL-4B-Instruct; REV=ebb281ec70b05090aa6165b016eac8ec08e71b17
PY=$W/.venv/bin/python; V=$W/.venv-vllm/bin/vllm; cd "$W/repo"
if [ "${TASK:-0}" = 1 ]; then MODE=given; else MODE=none; fi
$PY - "$X" "$R" "$MODE" <<'P'
import json, sys, pathlib
x, r = map(pathlib.Path, sys.argv[1:3])
given = sys.argv[3] == "given"
rows = [json.loads(l) for l in open(x / "episodes.jsonl")]
(r / "segments.jsonl").write_text("".join(json.dumps({"segment_id": e["episode_id"], "video": "", "start_sec": 0,
    "end_sec": 0, "task": e["instruction"] if given else "not given", "label": e["instruction"],
    "subset": "libero_goal"}) + "\n" for e in rows))
print("LABEL|demonstrations", len(rows))
P
up() { for _ in $(seq 120); do sleep 10; curl -sf "http://127.0.0.1:$1/v1/models" >/dev/null && return 0; done; return 1; }
nohup $V serve $BASE --revision $REV --host 127.0.0.1 --port 8000 --enable-lora --max-lora-rank 16 \
  --lora-modules "$M=$A" --max-model-len 16384 --limit-mm-per-prompt '{"image": 8}' --max-num-seqs 16 \
  --gpu-memory-utilization 0.90 > "$R/vllm-label.log" 2>&1 &
up 8000 || { echo "LABEL|server failed"; exit 1; }
for _ in 1 2 3; do $PY -m benchmark.label --root "$R" --out "$R/preds.jsonl" --model "$M" --frames-root "$X/frames" --task-mode "$MODE" && break; done
pkill -f "[v]llm serve"; sleep 20
$PY - "$R" <<'P'
import json, sys, pathlib
r = pathlib.Path(sys.argv[1])
p = {x["segment_id"]: x for x in map(json.loads, open(r / "preds.jsonl"))}
seg = [json.loads(l) for l in open(r / "segments.jsonl")]
bad = [s["segment_id"] for s in seg if p.get(s["segment_id"], {}).get("failed", True)]
(r / "labels.jsonl").write_text("".join(json.dumps({"episode_id": s["segment_id"], "instruction": p[s["segment_id"]]["label"]}) + "\n"
                                       for s in seg if s["segment_id"] not in bad))
print("LABEL|labeled", len(seg) - len(bad), "failed", len(bad))
P
if [ "${JUDGE:-0}" = 1 ]; then
  nohup $V serve $W/models/Qwen3-32B-AWQ --served-model-name Qwen/Qwen3-32B-AWQ --host 127.0.0.1 --port 8001 \
    --max-model-len 4096 --max-num-seqs 64 --gpu-memory-utilization 0.90 > "$R/vllm-judge.log" 2>&1 &
  up 8001 || { echo "LABEL|judge server failed"; exit 1; }
  $PY -m benchmark.judge --root "$R" --preds "$R/preds.jsonl" --out "$R/judged.jsonl" \
    --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ --cache "$W/runs/judge_cache.jsonl"
  pkill -f "[v]llm serve"
fi
echo "LABEL|done"
