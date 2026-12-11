"""Check that the serving environment sees vLLM, the expected torch build and the GPUs."""

import sys

import torch
import vllm


def main() -> int:
    print(f"vLLM:   {vllm.__version__}")
    print(f"Torch:  {torch.__version__}")
    print(f"CUDA:   {torch.version.cuda}")
    available = torch.cuda.is_available()
    print(f"GPU available: {available}")
    for index in range(torch.cuda.device_count()):
        print(f"  cuda:{index} {torch.cuda.get_device_name(index)}")
    return 0 if available else 1


if __name__ == "__main__":
    sys.exit(main())
