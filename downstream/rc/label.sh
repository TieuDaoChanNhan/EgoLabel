#!/usr/bin/env bash
# Label every converted RoboCerebra step (5 frames + the overall task) with B, the untrained 4B and Qwen3.6-27B, then
# judge each label against the dataset's step text. Needs the benchmark environment in $HOME/bw and the judge weights.
set -uo pipefail
W=$HOME/bw; G=$HOME/rc/gold; O=$HOME/rc/labels; mkdir -p "$O/logs"
PY=$W/.venv/bin/python; V=$W/.venv-vllm/bin/vllm; cd "$W/repo"; export HF_HUB_OFFLINE=1
say() { echo "RCL|$(date -u '+%H:%M:%S')|$*"; }
SPID=""
stop() { [ -n "$SPID" ] && kill -TERM -- -"$SPID" 2>/dev/null; sleep 25; [ -n "$SPID" ] && kill -KILL -- -"$SPID" 2>/dev/null; SPID=""; sleep 5; }
trap stop EXIT
serve() { local n=$1; shift
  setsid "$V" serve "$@" --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.90 > "$O/logs/vllm-$n.log" 2>&1 & SPID=$!
  for _ in $(seq 180); do sleep 10; curl -sf http://127.0.0.1:8000/v1/models >/dev/null && return 0; kill -0 $SPID 2>/dev/null || return 1; done; return 1; }
label() { # <key> <served name>
  r=$O/$1; mkdir -p "$r"
  $PY - "$G/index.jsonl" "$r/segments.jsonl" <<'P'
import json, sys
with open(sys.argv[2], "w") as out:
    for e in map(json.loads, open(sys.argv[1])):
        out.write(json.dumps({"segment_id": e["episode_id"], "video": "", "start_sec": 0, "end_sec": 0,
                              "task": e["task"], "label": e["instruction"], "subset": "robocerebra"}) + "\n")
P
  say "label $1"
  for _ in 1 2 3; do $PY -m benchmark.label --root "$r" --out "$r/preds.jsonl" --model "$2" --frames-root "$G/frames" --task-mode given >> "$O/logs/label-$1.log" 2>&1 && break; done
  say "done $1 rows=$(wc -l < "$r/preds.jsonl")"; }
vl=(--max-model-len 16384 --limit-mm-per-prompt '{"image": 8}' --max-num-seqs 16)
serve 4b Qwen/Qwen3-VL-4B-Instruct --revision ebb281ec70b05090aa6165b016eac8ec08e71b17 --enable-lora --max-lora-rank 16 \
  --lora-modules "B=$HOME/v4/runs/bfull-grpo/adapter_step480" "${vl[@]}" || { say "server failed 4b"; exit 1; }
label B B; label base4b Qwen/Qwen3-VL-4B-Instruct; stop
serve qwen36 "$HOME/v3/models/Qwen3.6-27B-AWQ-INT4" --served-model-name qwen36 "${vl[@]}" && label qwen36 qwen36; stop
serve judge "$W/models/Qwen3-32B-AWQ" --served-model-name Qwen/Qwen3-32B-AWQ --max-model-len 4096 --max-num-seqs 64 || { say "server failed judge"; exit 1; }
for r in "$O"/B "$O"/base4b "$O"/qwen36; do
  [ -f "$r/preds.jsonl" ] || continue
  $PY -m benchmark.judge --root "$r" --preds "$r/preds.jsonl" --out "$r/judged.jsonl" --base-url http://127.0.0.1:8000/v1 \
    --model Qwen/Qwen3-32B-AWQ --cache "$W/runs/judge_cache.jsonl" 2>&1 | grep -E "^JUDGE|accuracy|rror" | sed "s/^/RCL|$(basename $r)|/"
  $PY - "$r" <<'P'
import json, sys, pathlib
r = pathlib.Path(sys.argv[1])
(r / "labels.jsonl").write_text("".join(json.dumps({"episode_id": p["segment_id"], "instruction": p["label"].strip()}) + "\n"
    for p in map(json.loads, open(r / "preds.jsonl")) if not p.get("failed") and p.get("label", "").strip()))
P
done
stop
say ALL_DONE
