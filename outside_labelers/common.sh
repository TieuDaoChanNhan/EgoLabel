# shellcheck shell=bash
# Shared paths and helpers for the outside-labeler comparison. Source it: `source common.sh`.
# Machine-specific paths go in local.env next to this file (git-ignored); a variable already set in
# the shell wins over local.env if local.env uses the ${VAR:-...} form.
#   EXT       data, runs, logs, model caches (~200 GB with Flora at full precision; default ./work)
#   PY        python of the main env (lerobot 0.7.0, transformers 5.22.1, torch 2.11 cu128; setup.sh)
#   VLLM_ENV  the vLLM 0.33 env (setup.sh)
#   GPU       which GPU a step uses (default 0, or a scheduler-assigned CUDA_VISIBLE_DEVICES)
#   LABELER   full (default): Qwen/Qwen3.6-27B bf16, same revision and server flags as zeroshot-v1 (>= 70 GB GPU)
#             awq: cyankiwi/Qwen3.6-27B-AWQ-INT4 on a 24 GB GPU: pipeline checks only; not comparable with the full-precision references, not reported
unset VIRTUAL_ENV
export PYTHONNOUSERSITE=1

OUT_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")  # this folder
[ -f "$OUT_DIR/local.env" ] && source "$OUT_DIR/local.env"
EGO=${EGO:-$(dirname "$OUT_DIR")}               # repo root (benchmark/ is imported from here)
EXT=${EXT:-$OUT_DIR/work}
export EGO EXT
WGO=$EXT/wgo                                    # benchmark.wgo_prepare output (mp4 + segments.jsonl)
LR=$EXT/lerobot_wgo                             # WGO as LeRobot v3.0 datasets (wgo_to_lerobot.py, pristine)
RUNS=$EXT/runs
LOGS=$EXT/logs
FLORA_HF=$EXT/vendor/flora_hf                   # non-weight files of nvidia/Flora-Captioner (code + configs)
FLORA_REV=95afc201c57aef375f158a8f9b8a1c355519088b
FLORA_4BIT=$EXT/flora_nf4                       # 4-bit copy (flora_to_nf4.py): checks only
FLORA_FULL=$EXT/flora_full                      # full-precision download (NVIDIA's loader, 109 GB)

PY=${PY:-$OUT_DIR/.venv/bin/python}
VLLM_ENV=${VLLM_ENV:-$OUT_DIR/.venv-srv}
VLLM=$VLLM_ENV/bin/vllm
GPU=${GPU:-${CUDA_VISIBLE_DEVICES:-0}}
export CUDA_VISIBLE_DEVICES=$GPU

# One HF cache per model on the data disk, written by the vLLM env's huggingface_hub: vLLM finds
# the files, and freeing a model = rm its dir.
HF_MODELS=$EXT/hf
export HF_HUB_ENABLE_HF_TRANSFER=0 TOKENIZERS_PARALLELISM=false

# Labeler for lerobot-annotate AND for the same-model per-segment baseline (only the pipeline differs).
LABELER=${LABELER:-full}
if [ "$LABELER" = awq ]; then
  LABELER_REPO=cyankiwi/Qwen3.6-27B-AWQ-INT4; LABELER_REV=46d3c4aca0cfa475e99283abe9fb1254df1eef03
  LABELER_NAME=qwen3.6-27b-awq; LABELER_TAG=qwen36-27b-awq; LABELER_GB=22
  LABELER_MAXLEN=${MAXLEN:-8192}; LABELER_SEQS=${SEQS:-4}; LABELER_UTIL=${GPU_UTIL:-0.95}
else  # as in benchmark/results/zeroshot-v1: same revision, same flags
  LABELER_REPO=Qwen/Qwen3.6-27B; LABELER_REV=1cda14dd71a3f47115850eb790f416f165da1cb5
  LABELER_NAME=Qwen/Qwen3.6-27B; LABELER_TAG=qwen36-27b; LABELER_GB=70
  LABELER_MAXLEN=${MAXLEN:-16384}; LABELER_SEQS=${SEQS:-16}; LABELER_UTIL=${GPU_UTIL:-0.90}
fi
# Judge exactly as in benchmark/ (results/zeroshot-v1/run.md).
JUDGE_REPO=Qwen/Qwen3-32B-AWQ
JUDGE_REV=0499c3ac83fdef8810b907a23894ba91e95eddd8
JUDGE_NAME=Qwen/Qwen3-32B-AWQ                   # served under the repo id, as in benchmark/

mkdir -p "$RUNS" "$LOGS"

vllm_env() {
  # JIT kernels: use the env's own CUDA 13 toolkit where it has one. Its nvcc (13.5) is newer than
  # its CUDA headers (13.0); the define below skips only CCCL's version check, which otherwise stops
  # FlashInfer's on-the-fly attention build (seen on a B200 node).
  local cu=$VLLM_ENV/lib/python3.12/site-packages/nvidia/cu13
  [ -d "$cu" ] && export CUDA_HOME=$cu PATH=$cu/bin:$PATH
  export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-} -DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"
  export PATH=$VLLM_ENV/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_LOGGING_LEVEL=WARNING
}

hf_home() { echo "$HF_MODELS/$(echo "$1" | tr '/' '_')"; }  # hf_home <repo> -> that model's cache dir

# serve <repo> <served name> <port> <log> [extra vllm flags...]; returns once /v1/models answers
serve() {
  local repo=$1 name=$2 port=$3 log=$4; shift 4
  # Same flags as benchmark/vm/serve.sh (model's own generation defaults; requests set temperature 0).
  ( vllm_env; HF_HOME=$(hf_home "$repo"); export HF_HOME HF_HUB_OFFLINE=1
    setsid nohup "$VLLM" serve "$repo" --served-model-name "$name" --host 127.0.0.1 --port "$port" \
      --dtype auto "$@" > "$log" 2>&1 & echo $! > "$log.pid" )
  for _ in $(seq 1 180); do
    curl -sf "http://127.0.0.1:$port/v1/models" > /dev/null && { echo "SERVE|$name ready on :$port"; return 0; }
    if ! kill -0 "$(cat "$log.pid")" 2> /dev/null; then echo "SERVE|$name died, see $log"; tail -20 "$log"; return 1; fi
    sleep 10
  done
  echo "SERVE|$name not ready after 30 min, see $log"; return 1
}

stop_serve() {  # stop_serve <log>: stops only this server (its own session), never other jobs
  local log=$1 sid
  [ -f "$log.pid" ] || return 0
  sid=$(cat "$log.pid")
  kill -- -"$sid" 2> /dev/null; sleep 5
  pkill -u "$USER" -s "$sid" 2> /dev/null; sleep 3   # leftovers of the same session (engine workers)
  rm -f "$log.pid"
}

gpu_free_gb() { nvidia-smi -i "$GPU" --query-gpu=memory.free --format=csv,noheader,nounits | awk '{printf "%d", $1/1024}'; }
gpu_total_gb() { nvidia-smi -i "$GPU" --query-gpu=memory.total --format=csv,noheader,nounits | awk '{printf "%d", $1/1024}'; }

need_gpu() {  # need_gpu <GB> [util]: refuse to start unless this GPU has room. A vLLM server takes
  # util x the WHOLE GPU and will not start if that is more than what is free.
  local need=${1:-22} util=${2:-} free total ask
  free=$(gpu_free_gb); total=$(gpu_total_gb); ask=$need
  [ -n "$util" ] && ask=$(awk -v u="$util" -v t="$total" -v n="$need" 'BEGIN{a=int(u*t+0.999); print (a>n?a:n)}')
  if [ "$free" -lt "$ask" ]; then
    echo "GPU|GPU $GPU: ${free} of ${total} GB free, this step needs ${ask} GB${util:+ (GPU_UTIL=$util of the whole GPU)}"
    if [ -n "$util" ] && [ $((free - 2)) -ge "$need" ]; then
      echo "GPU|it fits with a smaller share: GPU_UTIL=$(awk -v f="$free" -v t="$total" 'BEGIN{printf "%.2f", int(100*(f-2)/t)/100}')"
    else
      echo "GPU|pick another GPU with GPU=<n> (check nvidia-smi)"
    fi
    echo "GPU|in use by:"; nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv
    return 1
  fi
}

fetch() {  # fetch <repo> [revision]: download weights into that model's own cache (vLLM env's hub)
  local repo=$1 rev=${2:-}
  echo "FETCH|$repo ${rev:+@$rev} (disk free: $(df -h "$EXT" | awk 'NR==2{print $4}'))"
  HF_HOME=$(hf_home "$repo") "$VLLM_ENV/bin/python" -c \
    "import sys; from huggingface_hub import snapshot_download as s; print(s(sys.argv[1], revision=sys.argv[2] or None))" \
    "$repo" "$rev"
}

drop_model() {  # drop_model <repo>: delete that model's cache dir (re-downloadable)
  local d; d=$(hf_home "$1")
  case "$d" in "$HF_MODELS"/*) [ -d "$d" ] && { du -sh "$d"; rm -rf "$d"; echo "DROP|$1"; } ;; esac
}

# lerobot-annotate settings, shared by the GPU run (gpu_1_annotate.sh) and the CPU oracle test
# (tests/run_oracle.sh) so both run the tool identically. Why each one: README "Settings and why".
annotate_flags() {  # annotate_flags <api_base> <model_id> <concurrency>  -> sets ANN_FLAGS
  ANN_FLAGS=(--vlm.auto_serve=false --vlm.api_base="$1" --vlm.model_id="$2"
    --vlm.temperature=0 --vlm.chat_template_kwargs='{"enable_thinking": false}'
    --vlm.client_concurrency="$3" --executor.episode_parallelism="$3"
    --interjections.enabled=false --vqa.enabled=false
    --plan.emit_plan=false --plan.emit_memory=false --plan.n_task_rephrasings=0
    --plan.derive_task_from_video=off --plan.plan_max_steps=24 --video_backend=pyav)
}
