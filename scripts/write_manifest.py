"""Write the serving manifest: what a client cannot observe from the endpoint itself.

Called by serve.sh before vLLM starts. Clients (e.g. WeightLab) copy this record
into their run metadata and cross-check it against /version and /v1/models.
"""

import argparse
import json
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--preset", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--host", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--max-num-seqs", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    parser.add_argument("--api-key-required", action="store_true")
    parser.add_argument("extra_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()

    extra_args = args.extra_args[1:] if args.extra_args[:1] == ["--"] else args.extra_args
    dtype = None
    if "--dtype" in extra_args and extra_args.index("--dtype") + 1 < len(extra_args):
        dtype = extra_args[extra_args.index("--dtype") + 1]

    repo_root = Path(git("rev-parse", "--show-toplevel"))
    preset = Path(args.preset).resolve()
    if preset.is_relative_to(repo_root):
        preset = preset.relative_to(repo_root)

    manifest = {
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "revision": args.revision,
        "serving_repo_commit": git("rev-parse", "HEAD"),
        # Uncommitted changes mean the commit does not fully describe this server.
        "serving_repo_dirty": bool(git("status", "--porcelain")),
        "preset": str(preset),
        "vllm_version": version("vllm"),
        "torch_version": version("torch"),
        "dtype": dtype,
        "max_model_len": args.max_model_len,
        "max_num_seqs": args.max_num_seqs,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "cuda_visible_devices": args.gpu,
        "host": args.host,
        "port": args.port,
        "api_key_required": args.api_key_required,
        "extra_args": extra_args,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Serving manifest: {args.output}")
    if manifest["serving_repo_dirty"]:
        print("warning: serving repository has uncommitted changes", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
