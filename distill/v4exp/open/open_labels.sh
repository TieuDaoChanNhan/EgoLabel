#!/usr/bin/env bash
# Open-teacher labels for the whole distill-v3 split: the 24,000 labels of distill-v2 (Qwen3.6-27B, prompt
# teacher-v1, from Hugging Face TieuDaoChanNhan/egolabel-v2-data teacher/qwen36/) plus new labels for the v3 SFT and
# GRPO rows they do not cover, written by the same model revision, prompt and server settings as distill-v2.
#   V2LABELS=<dir with the two train_labels_cleaned_*.jsonl> bash distill/v4exp/open/open_labels.sh
# Writes ~/v4/data/labels/open/{sft,grpo}/labels.jsonl in the format of --labels-cleaned.
set -uo pipefail
V=$HOME/v4; O=$V/data/labels/open; PY=$HOME/bench2/.venv-vllm/bin; L=$V/logs/open.log
M=$HOME/v3/models/Qwen3.6-27B-AWQ-INT4   # cyankiwi/Qwen3.6-27B-AWQ-INT4 @46d3c4aca0cfa475e99283abe9fb1254df1eef03
log(){ echo "OPEN|$(date -u +%FT%TZ)|$*" | tee -a $L; }
mkdir -p $O/sft $O/grpo
cat ${V2LABELS:?}/train_labels_cleaned_*.jsonl > $O/v2_labels.jsonl
$PY/python - $O $V/data/split <<'PY' || exit 1
import json, sys
o, sp = sys.argv[1:3]
have = {r["segment_id"] for r in map(json.loads, open(f"{o}/v2_labels.jsonl")) if r.get("label") and not r.get("failed")}
todo = [r for s in ("sft", "grpo") for r in map(json.loads, open(f"{sp}/{s}.jsonl")) if r["segment_id"] not in have]
open(f"{o}/todo.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in todo))
print("OPEN|v2 labels", len(have), "to label", len(todo))
PY
log "serve teacher"
$PY/vllm serve $M --served-model-name teacher --host 127.0.0.1 --port 8000 --gpu-memory-utilization 0.90 \
  --max-model-len 8192 --limit-mm-per-prompt '{"image": 5}' --max-num-seqs 64 > $V/logs/open_serve.log 2>&1 & SP=$!
for _ in $(seq 180); do sleep 10; curl -sf localhost:8000/v1/models >/dev/null && break; kill -0 $SP 2>/dev/null || { log "ABORT server died"; exit 1; }; done
log "label start"
(cd $V/repo && PYTHONPATH=$V/repo $PY/python distill/teacher/rewrite_labels.py --rows $O/todo.jsonl --frames-root $V/frames \
  --out $O/new_labels.jsonl --base-url http://127.0.0.1:8000/v1 --model teacher --teacher qwen36 --workers 16) >> $L 2>&1
RC=$?; kill $SP; sleep 20; kill -9 $SP 2>/dev/null
log "label end rc=$RC"
$PY/python - $O $V/data/split <<'PY'
import json, sys
o, sp = sys.argv[1:3]
lab = {}
for f in ("v2_labels.jsonl", "new_labels.jsonl"):
    for r in map(json.loads, open(f"{o}/{f}")):
        if r.get("label") and not r.get("failed"):
            lab[r["segment_id"]] = r["label"]
for s in ("sft", "grpo"):
    rows = [json.loads(l) for l in open(f"{sp}/{s}.jsonl")]
    out = [{"segment_id": r["segment_id"], "label": lab.get(r["segment_id"], ""), "failed": r["segment_id"] not in lab} for r in rows]
    open(f"{o}/{s}/labels.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in out))
    print(f"OPEN|{s}: {len(rows)} rows, {sum(not x['failed'] for x in out)} labelled")
PY
log "open labels done"
