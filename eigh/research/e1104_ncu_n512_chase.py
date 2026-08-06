"""One post-capture E1102 n512 chase launch for Nsight Compute."""

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


@torch.no_grad()
def main() -> None:
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    original = sub._e214_band32_to_tridiagonal_n512
    captured = []

    def capture(matrix):
        captured.append(matrix.detach().clone())
        return original(matrix)

    sub._e214_band32_to_tridiagonal_n512 = capture
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e214_band32_to_tridiagonal_n512 = original
    if len(captured) != 1:
        raise RuntimeError(f"expected one n512 chase operand, got {len(captured)}")

    sub._e214_n512_cluster8_kernel()
    torch.cuda.synchronize()
    output = original(captured[0])
    torch.cuda.synchronize()
    print(float(output[0][0, 0, 0]))


if __name__ == "__main__":
    main()
