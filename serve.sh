#!/usr/bin/env bash
# Serve one model with vLLM on an OpenAI-compatible endpoint.
# Usage: ./serve.sh models/<model>.env
# Overridable from the environment: GPU, HOST, PORT, MAX_MODEL_LEN, MAX_NUM_SEQS,
# GPU_MEMORY_UTILIZATION, HF_HOME, SERVING_MANIFEST. If VLLM_API_KEY is set, vLLM
# requires it on /v1.
set -euo pipefail

if [[ $# -ne 1 || ! -f "$1" ]]; then
  echo "usage: $0 models/<model>.env" >&2
  exit 2
fi
preset_file=$(realpath "$1")
cd "$(dirname "$0")"

# Presets are parsed as KEY=VALUE data, never sourced or evaluated.
allowed_keys=" MODEL REVISION MAX_MODEL_LEN MAX_NUM_SEQS GPU_MEMORY_UTILIZATION EXTRA_ARGS "
declare -A preset=()
line_number=0
while IFS= read -r line || [[ -n "$line" ]]; do
  line_number=$((line_number + 1))
  [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
  if [[ ! "$line" =~ ^([A-Z_]+)=(.*)$ ]]; then
    echo "$preset_file:$line_number: expected KEY=VALUE" >&2
    exit 2
  fi
  key=${BASH_REMATCH[1]}
  value=${BASH_REMATCH[2]}
  if [[ "$allowed_keys" != *" $key "* ]]; then
    echo "$preset_file:$line_number: unknown key $key" >&2
    exit 2
  fi
  if [[ "$value" =~ ^\"(.*)\"$ ]]; then
    value=${BASH_REMATCH[1]}
  fi
  preset[$key]=$value
done < "$preset_file"

MODEL=${preset[MODEL]:-}
REVISION=${preset[REVISION]:-}
: "${MODEL:?MODEL not set in $preset_file}"
: "${REVISION:?REVISION not set in $preset_file (pin a commit for provenance)}"
# Explicit environment values take precedence over the preset.
MAX_MODEL_LEN=${MAX_MODEL_LEN:-${preset[MAX_MODEL_LEN]:?MAX_MODEL_LEN not set}}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-${preset[MAX_NUM_SEQS]:?MAX_NUM_SEQS not set}}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-${preset[GPU_MEMORY_UTILIZATION]:?GPU_MEMORY_UTILIZATION not set}}
# Split on whitespace into an array, without glob expansion. Values containing
# spaces (e.g. JSON) are not supported here; pass them on the command line instead.
read -r -a extra_args <<< "${preset[EXTRA_ARGS]:-}"

GPU=${GPU:-0}
HOST=${HOST:-127.0.0.1}
PORT=${PORT:-8000}
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
# One manifest per launch; logs/serving-<port>.json links to the latest one.
link_manifest=false
if [[ -z "${SERVING_MANIFEST:-}" ]]; then
  SERVING_MANIFEST=logs/serving-$PORT-$(date -u +%Y%m%dT%H%M%SZ).json
  link_manifest=true
fi

auth="no API key"
[[ -n "${VLLM_API_KEY:-}" ]] && auth="API key required"
echo "Serving $MODEL@$REVISION on http://$HOST:$PORT (GPU $GPU, max_model_len $MAX_MODEL_LEN, $auth)"
api_key_flag=()
[[ -n "${VLLM_API_KEY:-}" ]] && api_key_flag=(--api-key-required)
uv run --frozen python scripts/write_manifest.py \
  --output "$SERVING_MANIFEST" \
  --preset "$preset_file" \
  --model "$MODEL" \
  --revision "$REVISION" \
  --host "$HOST" \
  --port "$PORT" \
  --gpu "$GPU" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  "${api_key_flag[@]}" \
  -- "${extra_args[@]}"
if $link_manifest; then
  ln -sfn "$(basename "$SERVING_MANIFEST")" "logs/serving-$PORT.json"
fi
CUDA_VISIBLE_DEVICES=$GPU exec uv run --frozen vllm serve "$MODEL" \
  --revision "$REVISION" \
  --host "$HOST" \
  --port "$PORT" \
  --max-model-len "$MAX_MODEL_LEN" \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  "${extra_args[@]}"
