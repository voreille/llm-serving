# llm-serving

Local serving of reasoning LLMs with [vLLM](https://docs.vllm.ai) behind an
OpenAI-compatible endpoint. Clients (e.g. WeightLab) only need the base URL and the
model name. This repository holds the pinned environment, per-model launch presets
and smoke tests; it does not contain model weights.

```text
pyproject.toml / uv.lock   vLLM 0.32.0 and CUDA 12.9 builds of torch, pinned
models/<model>.env         launch preset per model (id, pinned revision, flags)
serve.sh                   starts vLLM for one preset
scripts/check_env.py       checks vLLM, torch/CUDA build and visible GPUs
scripts/check_endpoint.py  checks a running endpoint: models, reasoning chat, tool calls
```

## Requirements

- Linux x86_64, NVIDIA driver supporting **CUDA 12.9** (driver 575.x). The lock
  pins CUDA 12.9 wheels on purpose: default PyPI builds of torch and torchcodec
  target CUDA 13 and fail to load on this driver. If the driver is upgraded to
  CUDA 13, switch the indexes in `pyproject.toml` and relock.
- [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv can install it).
- One GPU with enough memory for the preset (Qwen3.8-27B in BF16: ~54 GB of
  weights on a 94 GB H100), and disk space for the weights in the Hugging Face cache.

## 1. Install

```bash
uv sync --frozen
```

This creates `.venv/` from `uv.lock`; no manual activation is needed when using
`uv run`. (In the claude-box container, the `uv` wrapper places the venv under
`/box/venvs/` instead.)

Check the environment:

```bash
uv run vllm --version
uv run python scripts/check_env.py
```

Expected: vLLM `0.32.0+cu129`, torch `2.13.0+cu129`, CUDA `12.9`, GPUs listed and
`GPU available: True`.

## 2. Serve

```bash
export HF_HOME="$HOME/.cache/huggingface"   # optional: where weights are cached
./serve.sh models/qwen3.8-27b.env
```

The first start downloads the weights (pinned revision) and compiles kernels and
CUDA graphs, which takes several minutes. The server is ready when the log shows
`Application startup complete`; the startup log also reports the KV cache size
and the maximum concurrency at the configured context length.

Defaults: GPU 0, `127.0.0.1:8000`. Override per launch without editing the preset:

```bash
GPU=1 PORT=8001 MAX_MODEL_LEN=32768 ./serve.sh models/qwen3.8-27b.env
```

| Variable | Default | Meaning |
| --- | --- | --- |
| `GPU` | `0` | Value of `CUDA_VISIBLE_DEVICES` for the server |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | Bind address; keep it on localhost |
| `MAX_MODEL_LEN` | preset | Maximum context (prompt + output) per request |
| `MAX_NUM_SEQS` | preset | Maximum concurrent sequences |
| `GPU_MEMORY_UTILIZATION` | preset | Fraction of GPU memory vLLM may use |
| `HF_HOME` | `~/.cache/huggingface` | Hugging Face cache location |

The server binds to localhost. Do not expose it on a public interface; use an SSH
tunnel to reach it from another machine.

### API key (recommended on shared machines)

Binding to localhost does not stop other users of the same machine from using
the server. If you set `VLLM_API_KEY`, vLLM requires it as a bearer token on
`/v1` endpoints. (Other routes, such as `/health` and `/metrics`, stay
unauthenticated.) The variable keeps the key off the command line, where other
users could see it with `ps`.

```bash
mkdir -p ~/.config/llm-serving
(umask 077; openssl rand -hex 32 > ~/.config/llm-serving/api_key)   # once, private
export VLLM_API_KEY=$(cat ~/.config/llm-serving/api_key)
./serve.sh models/qwen3.8-27b.env
```

Clients pass the same key: `check_endpoint.py` reads `VLLM_API_KEY`, `curl` needs
`-H "Authorization: Bearer $VLLM_API_KEY"`, and the OpenAI client takes
`api_key=...`. Never put the key in a preset or commit it.

With WeightLab on the same node, keep the LLM on GPU 0 and the target-model and
evaluation work on GPU 1.

### Serving manifest

Before starting vLLM, `serve.sh` writes a timestamped manifest,
`logs/serving-<port>-<UTC time>.json`, and points `logs/serving-<port>.json` at it,
so earlier launches keep their records (override the path with `SERVING_MANIFEST`). It records what clients cannot observe from the endpoint:
model and pinned revision, this repository's commit and whether it had
uncommitted changes, vLLM and torch versions, dtype, context length, concurrency,
GPU and all extra flags. Clients should copy it into their run records and
cross-check it against the live endpoint: `GET /version` (vLLM version, no auth)
and `GET /v1/models` (served model id and actual `max_model_len`). Serve from a
clean checkout for any run whose results you intend to report.

## 3. Test the endpoint

In another shell, once the server is ready:

```bash
uv run python scripts/check_endpoint.py
```

It checks that `/v1/models` lists the model, that a chat completion returns an
answer with the reasoning parsed into a separate field, and that a tool call
round trip works (the model calls a dummy tool and uses its result). It exits
non-zero on failure. By default a missing reasoning field and a final answer that
ignores the tool result are warnings; use `--strict` to make them failures, e.g.
before relying on a new model or vLLM version. Options: `--base-url`, `--model`,
`--max-tokens`, `--reasoning-effort`, `--skip-tools`, `--strict`.

Manual checks:

```bash
curl http://127.0.0.1:8000/v1/models

curl http://127.0.0.1:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "Qwen/Qwen3.8-27B",
        "messages": [{"role": "user", "content": "Explain the relationship between PCA and SVD."}],
        "max_tokens": 4096
    }'
```

From Python (the `openai` package is in this environment):

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")
response = client.chat.completions.create(
    model="Qwen/Qwen3.8-27B",
    messages=[{"role": "user", "content": "Explain PCA."}],
)
message = response.choices[0].message
print(message.content)
print(getattr(message, "reasoning_content", None) or (message.model_extra or {}).get("reasoning"))
```

## Benchmarking

`vllm bench serve` is a load-generating client shipped with vLLM: it sends
requests to the running server and reports throughput and latency. It does not
start a server. A single-stream run, matching a serial agent loop:

```bash
uv run vllm bench serve --model Qwen/Qwen3.8-27B --dataset-name random \
  --random-input-len 2000 --random-output-len 1000 --ignore-eos \
  --num-prompts 10 --num-warmups 1 --max-concurrency 1 --temperature 1.0 \
  --save-result --result-dir logs/bench --result-filename <preset>-c1.json
```

Key numbers: output token throughput, mean TPOT (time per output token) and, with
speculative decoding, acceptance length. Random prompts understate speculative
acceptance, so confirm on a real prompt with `scripts/check_endpoint.py`. Record
results in [docs/progress.md](docs/progress.md).

## Model presets

Results behind these choices are in [docs/progress.md](docs/progress.md).

`models/qwen3.8-27b.env` follows the
[vLLM recipe](https://recipes.vllm.ai/Qwen/Qwen3.8-27B) for text serving:

- `--revision` pins the Hugging Face commit; record it with every client run.
- `--language-model-only` skips the vision encoder (the checkpoint is a
  vision-language model) and frees memory for the KV cache.
- `--tool-call-parser qwen3_coder` and `--reasoning-parser qwen3` match the model's
  tool-call and thinking formats.
- `MAX_MODEL_LEN=131072`: the native context is 262,144 tokens; 128k leaves a
  large KV pool on one H100. Raise it if the startup log shows enough KV capacity.
- `--speculative-config {"method":"mtp","num_speculative_tokens":3}`: MTP
  speculative decoding with the checkpoint's built-in draft head (default).
  ~2.3× faster single-stream generation in our benchmark; same output
  distribution, but outputs are not bit-identical to plain decoding.

`models/qwen3.8-27b-nomtp.env` is identical without MTP, for comparisons or if
speculative decoding causes problems.

Sampling and reasoning settings are chosen by the client per request. The model
card recommends `temperature=1.0, top_p=0.95, top_k=20` in thinking mode and
supports `reasoning_effort` (`low`, `medium`, `xhigh`).

To add a model, copy a preset, set `MODEL`, pin `REVISION` to a commit (from
`https://huggingface.co/api/models/<id>`) and take the flags from the model's
vLLM recipe or model card.

Presets are data, not shell scripts: `serve.sh` reads plain `KEY=VALUE` lines
(comments and blank lines allowed), accepts only the keys above, never evaluates
values, and splits `EXTRA_ARGS` on whitespace without glob expansion. Arguments
whose value contains spaces (e.g. JSON for `--hf-overrides`) are therefore not
supported in a preset.

## Upgrading vLLM

1. Set the new version in `pyproject.toml` (`vllm==...` and the `vllm-cu129`
   index URL) and update the torch, torchaudio, torchvision and torchcodec pins
   to the versions that vLLM release requires, from the CUDA 12.9 index.
2. `uv lock`, `uv sync`, then run both checks above.
3. Confirm no installed library needs CUDA 13 (e.g. `libnvrtc.so.13`). One
   transitive package, `nvidia-cutlass-dsl-libs-cu13` (via `nvidia-cudnn-frontend`),
   is currently installed but nothing links to it; watch for errors from it at runtime.
