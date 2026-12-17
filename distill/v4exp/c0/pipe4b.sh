#!/usr/bin/env bash
# End to end on WGO-Bench: FLORA-TempSeg boundaries (made on the 5090) + our 4B labeler (v3 cleaned DS seed 1,
# highest val 43.62), judged by Qwen3-32B-AWQ with the wgo harness. Waits for experiment B to leave the GPU.
set -uo pipefail
V=$HOME/v4/pipe; L=$V/run.log; VL=$HOME/bench2/.venv-vllm/bin; H=$HOME/c0/venv/bin; W=$V/root
B4=$HOME/v3/models/Qwen3-VL-4B-Instruct; A=$HOME/v3/adapters/b-v3-s2-Cds-s1; J=$HOME/bench2/models/Qwen3-32B-AWQ
log(){ echo "PIPE|$(date -u +%FT%TZ)|$*" | tee -a $L; }
die(){ log "ABORT: $*"; [ -n "${SP:-}" ] && kill $SP 2>/dev/null; exit 1; }
serve(){ local m=$1 n=$2 p=$3; shift 3
  $VL/vllm serve $m --served-model-name $n --host 127.0.0.1 --port $p --gpu-memory-utilization 0.85 "$@" > $V/serve.log 2>&1 &
  SP=$!; for _ in $(seq 180); do sleep 10; curl -sf http://127.0.0.1:$p/v1/models >/dev/null && return 0; kill -0 $SP 2>/dev/null || break; done; die "server $n did not start"; }
stop(){ kill $SP 2>/dev/null; sleep 20; kill -9 $SP 2>/dev/null; SP=; }
log "queued: waiting for B to end"
until grep -qE "bfull done|ABORT" $HOME/v4/logs/bfull.log; do sleep 60; done
sleep 60; log "start"
mkdir -p $W; ln -sfn $HOME/bw/data/wgo/videos $W/videos
python3 - $HOME/bw/data/wgo/segments.jsonl $V/flora_segments.jsonl $W/segments.jsonl <<'PY' || die "build root"
import json, sys
gold, flora, out = sys.argv[1:4]
meta = {}
for l in open(gold):
    r = json.loads(l); meta[r["episode_id"]] = {k: r[k] for k in ("subset", "video", "task")}
rows = [dict(meta[e["episode_id"]], segment_id=f'{e["episode_id"]}/{i:03d}', episode_id=e["episode_id"],
             start_sec=s["start_sec"], end_sec=s["end_sec"], label="")
        for e in map(json.loads, open(flora)) for i, s in enumerate(e["segments"])]
open(out, "w").write("".join(json.dumps(r) + "\n" for r in rows))
print("ROOT", len(rows), "segments")
PY
serve $B4 base 8000 --enable-lora --max-lora-rank 16 --lora-modules ours=$A --max-model-len 16384 --limit-mm-per-prompt '{"image": 8}'
for m in given none; do
  (cd $HOME/bw/repo && $VL/python -m benchmark.label --root $W --out $V/preds_$m.jsonl --base-url http://127.0.0.1:8000/v1 \
    --model ours --task-mode $m --frames 5 --workers 16) >> $V/label_$m.log 2>&1 || die "label $m"
done
stop; log "labels done"
for m in given none; do
  python3 - $V/flora_segments.jsonl $V/preds_$m.jsonl $V/flora_ours_$m.jsonl <<'PY' || die "merge $m"
import json, sys
flora, preds, out = sys.argv[1:4]
lab = {r["segment_id"]: r["label"] for r in map(json.loads, open(preds))}
rows = [json.loads(l) for l in open(flora)]
for e in rows:
    for i, s in enumerate(e["segments"]):
        s["label"] = lab[f'{e["episode_id"]}/{i:03d}']
open(out, "w").write("".join(json.dumps(e) + "\n" for e in rows))
PY
  R=$V/runs/flora-ours-$m
  $H/python -m subtask_eval.annotators.imported --format jsonl --src $V/flora_ours_$m.jsonl --root $HOME/bw/data/wgo --out $R --name flora-ours-$m >> $L 2>&1 \
    && $H/subtask-eval score --root $HOME/bw/data/wgo --run $R --write-pairs >> $L 2>&1 || die "import $m"
done
serve $J Qwen/Qwen3-32B-AWQ 8001 --max-model-len 8192
for m in given none; do R=$V/runs/flora-ours-$m
  $H/subtask-eval judge --run $R --model Qwen/Qwen3-32B-AWQ --base-url http://127.0.0.1:8001/v1 >> $L 2>&1 || die "judge $m"
  $H/subtask-eval score --root $HOME/bw/data/wgo --run $R >> $L 2>&1 && log "flora-ours-$m: scored"
done
stop; log "pipe done"
