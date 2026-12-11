# CLAUDE.md — llm-serving

Pinned vLLM environment, model presets and endpoint checks for local LLM serving.
Clients such as WeightLab only use the OpenAI-compatible endpoint.

## Conventions

- Use `uv` with the committed `uv.lock`; keep torch-family packages on the CUDA 12.9
  index (see README, "Upgrading vLLM").
- Presets in `models/` are data (`KEY=VALUE`), never shell code. Pin `REVISION`.
- Do not start servers, download models or expose network services without
  explicit approval; bind to localhost.
- Record tests, benchmarks and their results as dated entries in
  `docs/progress.md` (setup, commands, raw numbers, conclusion, where the decision
  was recorded). Keep README rules short and link to the evidence instead.

## Git

- One change per commit, clear messages.
- No Claude attribution in commits or PRs: no `Co-Authored-By: Claude ...` or
  `Claude-Session: ...` trailers, no "Generated with Claude Code" footer.
