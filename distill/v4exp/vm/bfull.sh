#!/usr/bin/env bash
# bfull.sh: experiment B on the whole SFT pool (4B student rewrites the teacher labels) -> SFT -> val -> GRPO 480 -> val
# -> one bench run for the checkpoint with the best val score. Reference: the v3 4B run (val 43.05, test 35.9).
set -uo pipefail
V=$HOME/v4; L=$V/logs/bfull.log; PY=$HOME/bench2/.venv-vllm/bin; M=$HOME/v3/models; B4=$M/Qwen3-VL-4B-Instruct
D=$V/data/labels/rewrite_full; R=$V/repo/distill/v4exp/self_rewrite.py
log(){ echo "V4|$(date -u +%FT%TZ)|$*" | tee -a $L; }
die(){ log "ABORT: $*"; [ -n "${SP:-}" ] && kill $SP 2>/dev/null; exit 1; }
serve(){ # model name port extra...
  local m=$1 n=$2 p=$3; shift 3
  $PY/vllm serve $m --served-model-name $n --host 127.0.0.1 --port $p --gpu-memory-utilization 0.85 --max-model-len 16384 "$@" > $V/logs/bfull_serve.log 2>&1 &
  SP=$!
  for _ in $(seq 120); do sleep 10; curl -sf http://127.0.0.1:$p/v1/models >/dev/null && return 0; kill -0 $SP 2>/dev/null || break; done
  die "server $n did not start"; }
stop(){ kill $SP 2>/dev/null; sleep 20; kill -9 $SP 2>/dev/null; SP=; }
rw(){ (cd $V/repo && PYTHONPATH=$V/repo $PY/python $R --train $V/data/split/sft.jsonl --labels $V/data/labels/sft/labels.jsonl --order-end 100000 \
  --frames-root $V/frames --out $D/labels.jsonl --stage $1 --url http://127.0.0.1:$2/v1 --model $3 --workers 32) >> $L 2>&1 || die "stage $1"; }
valq(){ local g=$1; shift
  env V=$HOME/v3 PY=$PY/python VLLM=$PY/vllm BASE=$B4 JUDGE=$HOME/bench2/models/Qwen3-32B-AWQ \
    bash $HOME/v3/repo/distill/v3/val_eval.sh $V/val_out/$g "$@" >> $V/logs/val_$g.log 2>&1; local rc=$?; log "val $g rc=$rc $*"; return $rc; }
log "bfull start"
mkdir -p $D
if [ ! -f $D/labels.jsonl ]; then
  serve $B4 base 8000 --limit-mm-per-prompt '{"image": 8}'; rw rewrite 8000 base; stop; log "rewrite done"
  serve $M/Qwen3.5-4B Qwen/Qwen3.5-4B 8010; rw judge 8010 Qwen/Qwen3.5-4B; stop; log "judge done"
fi
N=$(wc -l < $D/labels.jsonl); K=$(grep -c '"rewritten": true' $D/labels.jsonl); log "labels n=$N kept=$K"
[ $N -gt 30000 ] && [ $((K*100/N)) -ge 40 ] && [ $((K*100/N)) -le 95 ] || die "rewrite stats out of range"
bash $V/v4_sft.sh bfull-sft $B4 $D/labels.jsonl 34000 "8000 16000 34000" 40000 >> $L 2>&1 || die "SFT"
LAST=$V/runs/bfull-sft/adapter_step$(ls -d $V/runs/bfull-sft/adapter_step* | sed 's/.*_step//' | sort -n | tail -1)
valq bfull sftlast=$LAST || die "val SFT"
bash $V/v4_grpo.sh bfull-grpo $B4 $LAST 480 80,160,240,320,400,480 30000 0.30 >> $L 2>&1 || die "GRPO"
valq bfull $(for s in 160 320 480; do echo g$s=$V/runs/bfull-grpo/adapter_step$s; done) || die "val GRPO"
best=$($PY/python - $V/val_out/bfull $V/runs/bfull-grpo <<'PY'
import sys, json
d, runs = sys.argv[1:3]
sc = {s: (json.load(open(f"{d}/score_g{s}_task.json"))["subset_avg"] + json.load(open(f"{d}/score_g{s}_notask.json"))["subset_avg"]) / 2 for s in (160, 320, 480)}
s = max(sc, key=sc.get); print(f"g{s}|{runs}/adapter_step{s}|{sc[s]:.4f}")
PY
) || die "select"
name=${best%%|*}; rest=${best#*|}; path=${rest%%|*}
log "best on val = $name (${rest##*|}) -> test once"
env W=$HOME/bw BASE=$B4 bash $HOME/v3/bench_v3.sh "test-bfull-$name=$path" >> $L 2>&1 || die "bench"
log "bfull done"
