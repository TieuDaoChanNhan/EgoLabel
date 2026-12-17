#!/usr/bin/env bash
# Open-teacher arms of the 2x2 (teacher: open Qwen3.6-27B or private Neon; labels used directly or relabelled by the
# student), with the recipe of bfull.sh (the private-teacher relabel run) and only the labels changed:
#   MODE=direct   SFT on the open-teacher labels
#   MODE=relabel  the base 4B relabels the open-teacher labels first (own zero-shot shots, judge check), SFT on those
# Then: val of the last SFT checkpoint, GRPO 480 steps (reward reference: the open-teacher labels, as bfull.sh used the
# Neon labels), val of g160/g320/g480, EgoLabel-Bench once for the best on val (only where the benchmark data is present;
# otherwise the best checkpoint is written to best.txt for a test elsewhere).
#   MODE=direct SFTVR=40000 GVR=30000 JU=0.30 bash open_runs.sh        (L40 settings of bfull.sh)
#   MODE=relabel SFTVR=26000 GVR=17500 JU=0.42 bash open_runs.sh       (RTX 5090)
# Needs ~/v4/data/labels/open/{sft,grpo}/labels.jsonl from open_labels.sh.
set -uo pipefail
MODE=${MODE:?direct or relabel}; SFTVR=${SFTVR:?}; GVR=${GVR:?}; JU=${JU:?}
V=$HOME/v4; L=$V/logs/open_$MODE.log; PY=$HOME/bench2/.venv-vllm/bin; M=$HOME/v3/models; B4=$M/Qwen3-VL-4B-Instruct
O=$V/data/labels/open; R=$V/data/labels/rewrite_open; RW=$V/repo/distill/v4exp/self_rewrite.py; RUN=open-$MODE
log(){ echo "OPENRUN|$(date -u +%FT%TZ)|$*" | tee -a $L; }
die(){ log "ABORT: $*"; [ -n "${SP:-}" ] && kill $SP 2>/dev/null; exit 1; }
serve(){ local m=$1 n=$2 p=$3; shift 3
  $PY/vllm serve $m --served-model-name $n --host 127.0.0.1 --port $p --gpu-memory-utilization 0.85 --max-model-len 16384 "$@" > $V/logs/${RUN}_serve.log 2>&1 & SP=$!
  for _ in $(seq 120); do sleep 10; curl -sf http://127.0.0.1:$p/v1/models >/dev/null && return 0; kill -0 $SP 2>/dev/null || break; done; die "server $n"; }
stop(){ kill $SP 2>/dev/null; sleep 20; kill -9 $SP 2>/dev/null; SP=; }
rw(){ (cd $V/repo && PYTHONPATH=$V/repo $PY/python $RW --train $V/data/split/sft.jsonl --labels $O/sft/labels.fixed.jsonl --order-end 100000 \
  --frames-root $V/frames --out $R/labels.jsonl --stage $1 --url http://127.0.0.1:$2/v1 --model $3 --workers 32) >> $L 2>&1 || die "stage $1"; }
valq(){ local g=$1; shift
  env V=$HOME/v3 PY=$PY/python VLLM=$PY/vllm BASE=$B4 JUDGE=$HOME/bench2/models/Qwen3-32B-AWQ \
    bash $HOME/v3/repo/distill/v3/val_eval.sh $V/val_out/$g "$@" >> $V/logs/val_$g.log 2>&1; local rc=$?; log "val $g rc=$rc $*"; return $rc; }
log "start $MODE"
# same pool as bfull.sh: segments without 5 cached frames are marked failed (distill/v4exp/vm/fix_labels.py)
$PY/python - $O $V/frames <<'PY' >> $L || die "fix labels"
import json, os, sys
o, fr = sys.argv[1:3]
for s in ("sft", "grpo"):
    rows = [json.loads(l) for l in open(f"{o}/{s}/labels.jsonl")]; bad = 0
    for r in rows:
        if not r.get("failed") and not all(os.path.isfile(f"{fr}/{r['segment_id']}/{i}.jpg") for i in range(5)):
            r["failed"] = True; r["label"] = ""; bad += 1
    open(f"{o}/{s}/labels.fixed.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
    print(f"OPENRUN|{s}: {len(rows)} rows, {sum(not r['failed'] for r in rows)} usable, {bad} without 5 frames")
PY
if [ $MODE = relabel ]; then
  mkdir -p $R
  if [ ! -f $R/labels.jsonl ]; then
    serve $B4 base 8000 --limit-mm-per-prompt '{"image": 8}'; rw zs 8000 base; stop
    serve $M/Qwen3.5-4B Qwen/Qwen3.5-4B 8010; rw shots 8010 Qwen/Qwen3.5-4B; stop
    serve $B4 base 8000 --limit-mm-per-prompt '{"image": 8}'; rw rewrite 8000 base; stop; log "rewrite done"
    serve $M/Qwen3.5-4B Qwen/Qwen3.5-4B 8010; rw judge 8010 Qwen/Qwen3.5-4B; stop; log "judge done"
  fi
  N=$(wc -l < $R/labels.jsonl); K=$(grep -c '"rewritten": true' $R/labels.jsonl); log "labels n=$N kept=$K"
  [ $N -gt 30000 ] && [ $((K*100/N)) -ge 40 ] && [ $((K*100/N)) -le 95 ] || die "rewrite stats out of range"
  SFTLAB=$R/labels.jsonl
else
  SFTLAB=$O/sft/labels.fixed.jsonl
fi
bash $V/v4_sft.sh $RUN-sft $B4 $SFTLAB 34000 "8000 16000 34000" $SFTVR >> $L 2>&1 || die "SFT"
LAST=$V/runs/$RUN-sft/adapter_step$(ls -d $V/runs/$RUN-sft/adapter_step* | sed 's/.*_step//' | sort -n | tail -1)
valq $RUN sftlast=$LAST || die "val SFT"
GRPO_LABELS=$O/grpo/labels.fixed.jsonl bash $V/v4_grpo.sh $RUN-grpo $B4 $LAST 480 80,160,240,320,400,480 $GVR $JU >> $L 2>&1 || die "GRPO"
valq $RUN $(for s in 160 320 480; do echo g$s=$V/runs/$RUN-grpo/adapter_step$s; done) || die "val GRPO"
best=$($PY/python - $V/val_out/$RUN $V/runs/$RUN-grpo <<'PY'
import sys, json
d, runs = sys.argv[1:3]
sc = {s: (json.load(open(f"{d}/score_g{s}_task.json"))["subset_avg"] + json.load(open(f"{d}/score_g{s}_notask.json"))["subset_avg"]) / 2 for s in (160, 320, 480)}
s = max(sc, key=sc.get); print(f"g{s}|{runs}/adapter_step{s}|{sc[s]:.4f}")
PY
) || die "select"
name=${best%%|*}; rest=${best#*|}; path=${rest%%|*}
log "best on val = $name (${rest##*|})"; echo "$name $path" > $V/runs/$RUN-grpo/best.txt
if [ -d $HOME/bw/data/wgo ] && [ -d $HOME/bw/data/fineart100 ]; then
  env W=$HOME/bw BASE=$B4 bash $HOME/v3/bench_v3.sh "test-$RUN-$name=$path" >> $L 2>&1 || die "bench"
  log "test done"
else
  log "no benchmark data here: test the best checkpoint elsewhere"
fi
log "$RUN done"
