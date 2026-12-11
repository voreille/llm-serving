# Progress log

Dated, append-only record of tests and benchmarks: setup, commands, raw results,
conclusion and where any resulting decision was recorded. Newest entries at the
bottom. Raw outputs stay in the ignored `logs/` directory of the machine that ran them.

Hardware for all entries unless stated: 2× NVIDIA H100 NVL (94 GB), driver
575.57.08 (CUDA 12.9), server on GPU 0.

## 2026-12-11 — Environment: CUDA 13 wheels from PyPI

Setup: commit `1d32fc0`, vLLM `0.32.0+cu129` from `wheels.vllm.ai`.

- First lock resolved torch `2.13.0` from PyPI with `nvidia-*-cu13` packages: [tool.uv.sources]
  applies to direct dependencies only.
- After pinning torch, torchaudio and torchvision to the cu129 index, `vllm --version`
  still failed: `OSError: libnvrtc.so.13` from torchcodec `1.0.0` (PyPI, CUDA 13).
- Fix: torchcodec `0.16.0+cu129` from the PyTorch cu129 index. Afterwards no
  installed shared library has a `NEEDED` entry for a `*.so.13` library
  (`readelf -d` over site-packages). `nvidia-cutlass-dsl-libs-cu13` (via
  `nvidia-cudnn-frontend`) remains installed but unlinked.
- `scripts/check_env.py`: vLLM 0.32.0, torch 2.13.0+cu129, CUDA 12.9, both GPUs
  visible.

Decision: torch-family packages are direct dependencies from the cu129 index;
recorded in `pyproject.toml` and README ("Requirements", "Upgrading vLLM").

## 2026-12-11 — First launch, plain decoding

Setup: preset `models/qwen3.8-27b.env` (BF16, `--language-model-only`,
`max_model_len` 131072, `max_num_seqs` 4), serving commit `7144c19` (inferred
from the launch time; that manifest was overwritten by the next launch, see below).

- Weights were already in the Hugging Face cache (52 GB with `du -L`; plain `du`
  reports ~11 MB because the blobs are symlinks). Startup warnings: FlashInfer
  precompiled kernels missing and GDN prefill JIT-compiled, so the first start
  compiles kernels for several minutes. Neither `vllm download-kernels` nor
  `--gdn-prefill-backend triton` has been evaluated.
- `scripts/check_endpoint.py` (default reasoning effort, i.e. `xhigh`): 2,616
  completion tokens (1,066 reasoning) in 47.6 s ≈ 55 tok/s. Reasoning parsed
  separately; tool call round trip correct (answer quotes 12.5 °C).
- Expected ceiling: a single decode stream reads ~54 GB of weights per token; at
  ~3.9 TB/s that is ~70 tok/s, so ~55 tok/s is near the hardware limit.

## 2026-12-11 — MTP speculative decoding vs plain decoding

Setup: `vllm bench serve`, random dataset, 2,000 input and 1,000 output tokens
(`--ignore-eos`), 10 prompts after 1 warmup, concurrency 1, temperature 1.0.
Plain: preset `qwen3.8-27b.env`. MTP: preset `qwen3.8-27b-mtp.env`
(`{"method":"mtp","num_speculative_tokens":3}`), serving commit `07c444d`, clean.
Results: `logs/bench/baseline-c1.json`, `logs/bench/mtp-c1.json`.

| Metric | Plain | MTP |
| --- | --- | --- |
| Duration (s) | 185.73 | 81.88 |
| Output throughput (tok/s) | 53.84 | 122.13 |
| Mean TPOT (ms) | 18.31 | 7.91 |
| Median TPOT (ms) | 18.33 | 6.18 |
| Mean ITL (ms) | 18.31 | 22.85 |
| Mean TTFT (ms) | 279.45 | 287.09 |
| Acceptance rate (%) | — | 63.13 |
| Acceptance length | — | 2.89 |
| Per-position acceptance (%) | — | 71.07 / 65.26 / 53.05 |

- Speedup: 2.27× output throughput. ITL is per streamed step, which carries
  several tokens with MTP; `Peak output token throughput` (45 tok/s) counts chunks
  and is not comparable.
- Acceptance on random prompts is below the 75–90% reported in the vLLM recipe;
  random text is less predictable.
- Real prompt with MTP, `check_endpoint.py --strict --reasoning-effort medium`:
  1,412 completion tokens (174 reasoning) in 11.7 s ≈ 121 tok/s; all strict checks
  passed. Throughput matches the random benchmark.
- Not measured: concurrency > 1 (speculative gains usually shrink with batch size)
  and output quality, beyond the strict functional checks.

Conclusion: MTP more than doubles single-stream speed without breaking reasoning
parsing or tool calls. Its sampling preserves the output distribution but is not
bit-identical to plain decoding.

Decision: pending — whether MTP becomes the default preset.

Process finding: `logs/serving-<port>.json` was overwritten on relaunch, losing the
plain-decoding manifest. Fixed in `3991603` (one timestamped manifest per launch).

## 2026-12-11 — Decision: MTP is the default preset

Based on the MTP benchmark above (2.27× single-stream throughput, strict endpoint
checks passing), `models/qwen3.8-27b.env` now enables MTP speculative decoding.
Plain decoding moved to `models/qwen3.8-27b-nomtp.env`; `qwen3.8-27b-mtp.env` was
removed.

Naming note for earlier entries: up to this entry, `qwen3.8-27b.env` meant plain
decoding (now `qwen3.8-27b-nomtp.env`) and `qwen3.8-27b-mtp.env` meant the MTP
preset (now `qwen3.8-27b.env`). Serving manifests record the full flags, so runs
remain identifiable regardless of preset names.
