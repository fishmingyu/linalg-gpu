from __future__ import annotations

import platform

import torch
import triton

from reference import check_implementation, generate_input
from submission import custom_kernel


def main() -> None:
    print(f"python={platform.python_version()}")
    print(f"torch={torch.__version__}")
    print(f"torch_cuda={torch.version.cuda}")
    print(f"triton={triton.__version__}")
    if not torch.cuda.is_available():
        raise RuntimeError("torch.cuda.is_available() is false")

    index = torch.cuda.current_device()
    print(f"device={torch.cuda.get_device_name(index)}")
    print(f"capability={torch.cuda.get_device_capability(index)}")
    print(f"arch_list={','.join(torch.cuda.get_arch_list())}")

    data = generate_input(batch=2, n=16, cond=2, seed=20260701, case="mixed")
    original = data.clone()
    output = custom_kernel(data)
    torch.cuda.synchronize()
    if not torch.equal(data, original):
        raise RuntimeError("custom_kernel modified its input")
    good, message = check_implementation(data, output)
    if not good:
        raise RuntimeError(message)
    print("smoke_check=pass")
    print(message)


if __name__ == "__main__":
    main()

