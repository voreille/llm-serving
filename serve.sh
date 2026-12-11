#!/usr/bin/env bash
# Serve one model with vLLM on an OpenAI-compatible endpoint.
# Usage: ./serve.sh models/<model>.env
# Overridable from the environment: GPU, HOST, PORT, MAX_MODEL_LEN, MAX_NUM_SEQS,
# GPU_MEMORY_UTILIZATION, HF_HOME.
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "usage: $0 models/<model>.env" >&2
  exit 2
fi

cd "$(dirname "$0")"
# Explicit environment values take precedence over the model file.
declare -A preset=()
for var in MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEMORY_UTILIZATION; do
  [[ -n "${!var:-}" ]] && preset[$var]=${!var}
done
# shellcheck disable=SC1090
source "$1"
for var in "${!preset[@]}"; do
  printf -v "$var" '%s' "${preset[$var]}"
done

: "${MODEL:?MODEL not set in $1}"
: "${REVISION:?REVISION not set in $1 (pin a commit for provenance)}"
GPU=${GPU:-0}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}

echo "Serving $MODEL@$REVISION on http://$HOST:$PORT (GPU $GPU, max_model_len $MAX_MODEL_LEN)"
# shellcheck disable=SC2086  # EXTRA_ARGS is intentionally word-split.
CUDA_VISIBLE_DEVICES=$GPU exec uv run --frozen vllm serve "$MODEL" \
  --revision "$REVISION" \
  --host "$HOST" \
  --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  $EXTRA_ARGS
