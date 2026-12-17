#!/usr/bin/env bash
# Shared settings for the distill job scripts. Sourced, not run.
set -euo pipefail
# Defaults are the VM layout; other machines set W, PY, REPO, HF and SYNC beforehand.
[ -f /data/env.sh ] && source /data/env.sh
W=${W:-/data/work}                # local work root; mirrored to the bucket under distill/
PY=${PY:-/data/venv-train/bin/python}
VLLM=${VLLM:-/data/venv-vllm/bin/vllm}
REPO=${REPO:-/data/egolabel/repo}
HF=${HF:-/data/venv-train/bin/hf}
SYNC=${SYNC:-bucket}              # bucket; hf (private HF dataset $HF_DATA_REPO, via hf_store.py); or none
HF_DATA_REPO=${HF_DATA_REPO:-}
mkdir -p "$W/logs"

# Pinned versions (as in distill/README.md).
STUDENT_4B=Qwen/Qwen3-VL-4B-Instruct;   STUDENT_4B_REV=ebb281ec70b05090aa6165b016eac8ec08e71b17
STUDENT_8B=Qwen/Qwen3-VL-8B-Instruct;   STUDENT_8B_REV=0c351dd01ed87e9c1b53cbc748cba10e6187ff3b
JUDGE=Qwen/Qwen3-32B-AWQ;               JUDGE_REV=0499c3ac83fdef8810b907a23894ba91e95eddd8
REWARD_JUDGE=Qwen/Qwen3.5-4B;           REWARD_JUDGE_REV=851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a   # GRPO reward only
TEACHER_QWEN36=cyankiwi/Qwen3.6-27B-AWQ-INT4;            TEACHER_QWEN36_REV=46d3c4aca0cfa475e99283abe9fb1254df1eef03
ROBOINTER=InternRobotics/RoboInter-Data;                 ROBOINTER_REV=0208b79c34eca4d214cdb5d07f5ae0f7cc634340
HDEPIC_ANN_COMMIT=9a47a428a90d83a2fd5d87356afe97bef5649989
HDEPIC_DL_COMMIT=d3431a3a9051cbcadeca98fbb86137605a017525
GALAXEA=OpenGalaxea/Galaxea-Open-World-Dataset;           GALAXEA_REV=df670d8dc3f2b369f55d28a3428b8639f0dab37d

# A 5090 has about 32,600 MiB usable; keep every server below 31,000 MiB like the original runs.
mem_util() { $PY -c "import torch; t=torch.cuda.get_device_properties(0).total_memory/2**20; print(round(min(0.95, ${1:-31000}/t), 3))"; }

# Paths are mirrored as $W/<path> <-> bucket distill/<path>, or <path> on the HF dataset with a
# leading data/ dropped (data/final -> final). Frames live on the HF dataset as tar shards, so
# `sync_down data/frames` downloads and unpacks them.
hf_path() { local p=${1#$W/}; echo "${p#data/}"; }
STORE="$REPO/distill/vm/hf_store.py"   # only used with SYNC=hf; not part of this release (use SYNC=none or the default sync.py)
sync_up() {
    case $SYNC in
        none) ;;
        hf) [ -e "$1" ] && $PY "$STORE" put --repo "$HF_DATA_REPO" --local "$1" --path "$(hf_path "$1")" ;;
        *) $PY "$REPO/distill/vm/sync.py" up "$1" ;;
    esac
}
sync_down() {
    case $SYNC in
        none) ;;
        hf) if [ "$1" = data/frames ]; then $PY "$STORE" fetch-frames --repo "$HF_DATA_REPO" --frames-root "$W/data/frames"
            else $PY "$STORE" get --repo "$HF_DATA_REPO" --path "$(hf_path "$1")" --local "$W/$1"; fi ;;
        *) $PY "$REPO/distill/vm/sync.py" down "$1" ;;
    esac
}
# Upload a folder every N seconds in the background while a long step runs (a lost session then
# loses at most N seconds of work). Usage: bg_sync_start <dir> [secs]; ...; bg_sync_stop
bg_sync_start() {
    [ "$SYNC" = none ] && return 0
    (while true; do sleep "${2:-900}"; sync_up "$1" >/dev/null 2>&1 || true; done) &
    echo $! >"$W/logs/bg_sync.pid"
}
bg_sync_stop() { [ -f "$W/logs/bg_sync.pid" ] && kill "$(cat "$W/logs/bg_sync.pid")" 2>/dev/null || true; }
# Never leave a background uploader or VRAM sampler behind when a job script exits.
trap 'bg_sync_stop; vram_stop' EXIT

# Start a vLLM server in the background and wait until it answers. Usage:
#   serve_start <port> <log> <model> [vllm args...]
serve_start() {
    local port=$1 log=$2; shift 2
    # A server left on this port (e.g. by a step that failed before serve_stop) would answer the
    # readiness check below in place of the new one; stop it first, or give up.
    if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; then
        echo "SERVE|port $port already in use, stopping the old server"; serve_stop "$port"
        pkill -f "vllm serve.*--port $port" 2>/dev/null || true; sleep 15
        if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; then echo "SERVE|port $port still in use"; return 1; fi
    fi
    $VLLM serve "$@" --host 127.0.0.1 --port "$port" >"$log" 2>&1 &
    echo $! >"$W/logs/server_$port.pid"
    for i in $(seq 1 180); do
        if ! kill -0 "$(cat "$W/logs/server_$port.pid")" 2>/dev/null; then echo "server on $port died, see $log"; return 1; fi
        if curl -sf "http://127.0.0.1:$port/v1/models" >/dev/null; then echo "SERVE|ready on $port after $((i * 10)) s"; return 0; fi
        [ $((i % 6)) = 0 ] && echo "SERVE|waiting $((i * 10)) s: $(tail -c 300 "$log" | tr '\r' '\n' | grep -v '^[[:space:]]*$' | tail -1)"
        if ! kill -0 "$(cat "$W/logs/server_$port.pid")" 2>/dev/null; then echo "server on $port died, see $log"; return 1; fi
        sleep 10
    done
    echo "server on $port not ready after 30 min"; return 1
}
serve_stop() {
    local port=$1
    if [ -f "$W/logs/server_$port.pid" ]; then kill "$(cat "$W/logs/server_$port.pid")" 2>/dev/null || true; sleep 15; fi
}

# Remove prediction rows that failed on an HTTP or connection error (the server was not reachable or
# did not serve that model), so a rerun labels them again; the judged and score files of that model
# are removed too, as they were made from those rows.
#   drop_http_failed <preds.jsonl>
drop_http_failed() {
    [ -s "$1" ] || return 0
    local n
    n=$($PY - "$1" <<'PYEOF'
import json, sys
from pathlib import Path
p = Path(sys.argv[1]); keep, drop = [], 0
for line in p.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    try:
        r = json.loads(line)
    except json.JSONDecodeError:
        continue
    raw = str(r.get("raw", ""))
    if r.get("failed") and (raw.startswith("HTTPError") or "Connection" in raw):
        drop += 1
    else:
        keep.append(line)
if drop:
    p.write_text("".join(l + chr(10) for l in keep), encoding="utf-8")
print(drop)
PYEOF
)
    if [ "$n" != 0 ]; then
        local d b; d=$(dirname "$1"); b=$(basename "$1" .jsonl); b=${b#preds_}
        rm -f "$d/judged_$b.jsonl" "$d/score_$b.json" "$d/score_bucket_$b.json" "$d"/compare_*"$b"*.json
        echo "PREDS|$1: dropped $n rows that failed on an HTTP error"
    fi
}

# Peak GPU memory sampler: writes one MiB value every 2 s to the given file until killed.
vram_start() { (while true; do nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits >>"$1"; sleep 2; done) & echo $! >"$W/logs/vram.pid"; }
vram_stop() { kill "$(cat "$W/logs/vram.pid" 2>/dev/null)" 2>/dev/null || true; }
