#!/usr/bin/env bash
# EgoLabel-Bench at 5/10/16/32 frames: EgoLabel, then Qwen3.6-27B (4-bit). One RTX 5090.
# Models live in RAM disk and are removed after use; outputs stay in ~/frames_run.
set -uo pipefail
W=$HOME/frames_run; M=/dev/shm/frames_models; mkdir -p $W/logs $M
export HF_HOME=$M/hf PYTHONPATH=$HOME/bv2/repo
PY=$HOME/bv2/.venv/bin/python; HFC=$HOME/fa_work/.venv/bin/hf; VLLM=$HOME/bench2/.venv-vllm/bin/vllm
ADAPTER=$HOME/backup/egolabel-bfull-grpo-step480
FRAMES="5 10 16 32"
OLD=$HOME/backup/egolabel-cleanedds-s0-step480   # the student before relabeling (v3 final, cleaned-ds seed 0)
frames_of() { case $1 in v3final|zs) echo 32;; *) echo "$FRAMES";; esac; }   # their 5/10/16 are already measured
say() { echo "FR|$(date -u '+%F %T')|$*"; }
SP=""
stop_server() { [ -n "$SP" ] && kill -TERM -- -$SP 2>/dev/null; sleep 25; [ -n "$SP" ] && kill -KILL -- -$SP 2>/dev/null; SP=""; sleep 5; }
trap stop_server EXIT
serve() {   # log-name port vllm-args...
  local n=$1 port=$2; shift 2
  setsid nohup $VLLM serve "$@" --host 127.0.0.1 --port $port > $W/logs/vllm-$n.log 2>&1 < /dev/null & SP=$!
  for _ in $(seq 180); do sleep 10; curl -sf http://127.0.0.1:$port/v1/models >/dev/null && { say "server $n up"; return 0; }; kill -0 $SP 2>/dev/null || break; done
  say "server $n FAILED"; tail -20 $W/logs/vllm-$n.log; return 1
}
fetch() {   # repo revision dir
  for i in 1 2 3 4 5; do
    say "download $1 try $i"
    $HFC download $1 --revision $2 --local-dir $M/$3 > $W/logs/dl-$3.log 2>&1 && { say "downloaded $1 $(du -sh $M/$3 | cut -f1)"; return 0; }
    sleep 60
  done
  say "download $1 FAILED"; return 1
}
label_all() {   # name served-model
  for f in $(frames_of $1); do for ts in wgo fineart100; do for m in task notask; do
    d=$W/out/$1/f$f/$ts/$m; mkdir -p $d
    for i in 1 2 3; do
      $PY -m benchmark.label --root $HOME/bv2/data/$ts --out $d/preds.jsonl --base-url http://127.0.0.1:8000/v1 --model $2 \
        --task-mode $([ $m = task ] && echo given || echo none) --frames $f --workers 8 >> $d/label.log 2>&1 && break
    done
    say "label $1 f$f $ts $m: $(wc -l < $d/preds.jsonl) rows, $(grep -c '"failed": true' $d/preds.jsonl) failed"
  done; done; done
}
judge_all() {   # name
  for f in $(frames_of $1); do for ts in wgo fineart100; do cl=episode; [ $ts = fineart100 ] && cl=task; for m in task notask; do
    d=$W/out/$1/f$f/$ts/$m
    $PY -m benchmark.judge --root $HOME/bv2/data/$ts --preds $d/preds.jsonl --out $d/judged.jsonl \
      --base-url http://127.0.0.1:8001/v1 --model Qwen/Qwen3-32B-AWQ --cache $W/judge_cache.jsonl > $d/judge.log 2>&1
    $PY -m benchmark.score --root $HOME/bv2/data/$ts --judged $d/judged.jsonl --preds $d/preds.jsonl --cluster $cl --out $d/score.json > $d/score.log 2>&1
    say "score $1 f$f $ts $m $($PY -c "import json,sys; print(round(json.load(open(sys.argv[1]))['subset_avg']*100,2))" $d/score.json)"
  done; done; done
  for f in $(frames_of $1); do
    say "MEAN $1 f$f $($PY -c "
import json,sys
v=[json.load(open(f'{sys.argv[1]}/{t}/{m}/score.json'))['subset_avg'] for t in ('wgo','fineart100') for m in ('task','notask')]
print(round(sum(v)*25,2))" $W/out/$1/f$f)"
  done
}
JUDGE_REV=0499c3ac83fdef8810b907a23894ba91e95eddd8
judge_phase() {   # names...
  fetch Qwen/Qwen3-32B-AWQ $JUDGE_REV judge || return 1
  serve judge 8001 $M/judge --served-model-name Qwen/Qwen3-32B-AWQ --max-model-len 4096 --max-num-seqs 64 --gpu-memory-utilization 0.90 || return 1
  for n in "$@"; do judge_all $n; done
  stop_server; rm -rf $M/judge
}

say "START on $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader)"
# 1. EgoLabel
if fetch Qwen/Qwen3-VL-4B-Instruct ebb281ec70b05090aa6165b016eac8ec08e71b17 base4b &&
   serve egolabel 8000 $M/base4b --served-model-name base --enable-lora --max-lora-rank 16 --lora-modules egolabel=$ADAPTER v3final=$OLD \
     --max-model-len 16384 --limit-mm-per-prompt '{"image": 32}' --max-num-seqs 16 --gpu-memory-utilization 0.90; then
  $PY -m benchmark.label --root $HOME/bv2/data/fineart100 --out $W/logs/smoke32.jsonl --base-url http://127.0.0.1:8000/v1 --model egolabel --frames 32 --limit 4 > $W/logs/smoke32.log 2>&1
  say "smoke 32 frames rc=$? $(head -c 200 $W/logs/smoke32.jsonl)"
  label_all egolabel egolabel
  label_all v3final v3final
  label_all zs base
  stop_server; rm -rf $M/base4b
  judge_phase egolabel v3final zs
else stop_server; say "EgoLabel phase FAILED"; rm -rf $M/base4b; fi
# 2. Qwen3.6-27B, 4-bit (the open teacher)
if fetch cyankiwi/Qwen3.6-27B-AWQ-INT4 46d3c4aca0cfa475e99283abe9fb1254df1eef03 q36 &&
   serve q36 8000 $M/q36 --served-model-name q36 --max-model-len 16384 --limit-mm-per-prompt '{"image": 32}' --max-num-seqs 8 --gpu-memory-utilization 0.92; then
  label_all qwen36awq q36
  stop_server; rm -rf $M/q36
  judge_phase qwen36awq
else stop_server; say "Qwen3.6 phase FAILED"; rm -rf $M/q36; fi
say "DONE"
