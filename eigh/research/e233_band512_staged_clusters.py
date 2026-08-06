"""Stage B32 chase columns across cluster8/4/2/1 ownership.

The active block count decreases monotonically from 16 to 1.  A fixed
cluster8 therefore leaves most ranks idle in the latter half of the serial
column chain.  Four dependent launches preserve the exact Householder order
while matching cluster size to the number of independent diagonal/cross
tiles in each column range.
"""

from __future__ import annotations

from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


RANGES = ((8, 0, 254), (4, 254, 382), (2, 382, 446), (1, 446, 510))


@lru_cache(maxsize=None)
def range_kernel(cluster_size: int, begin: int, end: int):
    name = f"research_n512_b32_c{cluster_size}_{begin}_{end}"
    loop = "for (int output_column = 0; output_column < n - 2; ++output_column)"
    replacement = f"for (int output_column = {begin}; output_column < {end}; ++output_column)"
    if cluster_size == 1:
        source = (
            sub._OWNED_N256_COLUMN_BASE_SOURCE
            .replace("constexpr int n = 512;", "constexpr int n = 512;")
            .replace("constexpr int bandwidth = 63;", "constexpr int bandwidth = 32;")
            .replace("constexpr int max_blocks = 9;", "constexpr int max_blocks = 16;")
            .replace("column_tiled_band_to_tridiagonal_512", name)
            .replace(loop, replacement)
        )
    else:
        shift = {2: 1, 4: 2, 8: 3}[cluster_size]
        source = (
            sub._e150_n352_cluster2_source()
            .replace("constexpr int n = 352;", "constexpr int n = 512;")
            .replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 16;")
            .replace(
                "__cluster_dims__(2, 1, 1)",
                f"__cluster_dims__({cluster_size}, 1, 1)",
            )
            .replace(
                "const int batch = blockIdx.x >> 1;",
                f"const int batch = blockIdx.x >> {shift};",
            )
            .replace("block += 2", f"block += {cluster_size}")
            .replace(sub._E150_N352_CLUSTER2_NAME, name)
            .replace(loop, replacement)
        )
    if loop in source:
        raise RuntimeError("column range replacement failed")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def staged_reduce(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    for cluster_size, begin, end in RANGES:
        range_kernel(cluster_size, begin, end).launch(
            (matrix.shape[0] * cluster_size, 1, 1),
            (512, 1, 1),
            (output, reflectors),
        )
    return output, reflectors


def timed(function, repeats=9, warmup=2):
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    last = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        last = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, last


@torch.no_grad()
def solve_band(matrix: torch.Tensor):
    tridiagonal, reflectors = staged_reduce(matrix)
    count = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((count, 512), device=matrix.device)
    workspace = torch.empty_like(matrix)
    sub._e187_mixed_tridiag24_kernel().launch(
        (count, 1, 1),
        (512, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    vectors = sub._e095_band32_backtransform(vectors, reflectors)
    return vectors, values


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    baseline_ms, baseline_samples, baseline = timed(
        lambda: sub._e214_band32_to_tridiagonal_n512(band)
    )
    staged_ms, staged_samples, staged = timed(lambda: staged_reduce(band))
    tri_delta = float((staged[0] - baseline[0]).abs().amax())
    print(
        f"band_batch={band.shape[0]} baseline_ms={baseline_ms:.6f} "
        f"samples={baseline_samples}",
        flush=True,
    )
    print(
        f"staged_ms={staged_ms:.6f} speedup={baseline_ms / staged_ms:.3f} "
        f"tri_delta={tri_delta:.3g} samples={staged_samples}",
        flush=True,
    )
    full_ms, full_samples, output = timed(lambda: solve_band(band), repeats=5)
    good, message = check_implementation(band, output)
    print(
        f"band_parent_ms={full_ms:.6f} samples={full_samples} "
        f"correct={good} {message}",
        flush=True,
    )

    original = sub._e214_band32_to_tridiagonal_n512
    try:
        baseline_parent_ms, baseline_parent_samples, baseline_output = timed(
            lambda: sub.custom_kernel(data), repeats=5
        )
        sub._e214_band32_to_tridiagonal_n512 = staged_reduce
        parent_ms, parent_samples, parent_output = timed(
            lambda: sub.custom_kernel(data), repeats=7
        )
    finally:
        sub._e214_band32_to_tridiagonal_n512 = original
    baseline_good, baseline_message = check_implementation(data, baseline_output)
    parent_good, parent_message = check_implementation(data, parent_output)
    print(
        f"baseline_parent_ms={baseline_parent_ms:.6f} "
        f"samples={baseline_parent_samples} correct={baseline_good} "
        f"{baseline_message}",
        flush=True,
    )
    print(
        f"staged_parent_ms={parent_ms:.6f} "
        f"speedup={baseline_parent_ms / parent_ms:.4f} "
        f"samples={parent_samples} correct={parent_good} {parent_message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
