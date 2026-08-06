"""Single production E549 chase launch for Nsight Compute."""

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import b200_band32_safe_quad as quad


@torch.no_grad()
def main():
    matrix = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = matrix[quad.exact_mask(matrix)].contiguous()
    band = quad.common_band(exact)[0]
    # Compile outside the profiled region, then issue one named kernel launch.
    sub._e549_band32_n1024_cluster4_kernel()
    torch.cuda.synchronize()
    output = sub._e549_band32_to_tridiagonal_n1024(band)
    torch.cuda.synchronize()
    print(float(output[0].diagonal(dim1=-2, dim2=-1).abs().sum().item()))


if __name__ == "__main__":
    main()
