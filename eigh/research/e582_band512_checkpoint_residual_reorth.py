"""Correct periodic residual-reorth checkpoints for native-band Lanczos.

Unlike E555, the checkpoint is applied to the newly formed residual before
its norm becomes the next off-diagonal beta.  Thus the three-term recurrence
uses a beta consistent with the vector that is actually normalized.  Between
checkpoints the cheap recurrence is unchanged.  Q is stored transposed and
the checkpoint uses E580's stable 16-warp panel projection.
"""

from __future__ import annotations

import argparse
import functools

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e553_band512_lanczos import SOURCE as LANCZOS_SOURCE
from research.e578_band512_residual_reorth import (
    EXPECTED_HASH,
    basis_diagnostics,
    production_band,
    require_source_hash,
    source_hash,
    timed,
)
from research.e580_band512_transposed_block_reorth import TRANSPOSED_REORTH


CHECKPOINT_REORTH = TRANSPOSED_REORTH.replace(
    "if (step + 1 < N) {",
    "if (step + 1 < N && (step + 1) % REORTH_INTERVAL == 0) {",
    1,
)


@functools.cache
def kernel(interval: int):
    if interval not in (1, 2, 4, 8, 16, 32):
        raise ValueError(interval)
    name = f"e582_band512_residual_checkpoint{interval}"
    source = LANCZOS_SOURCE
    source = source.replace(
        "float* __restrict__ tridiagonal) {",
        "float* __restrict__ tridiagonal,\n"
        "    float* __restrict__ corrections) {",
        1,
    )
    source = source.replace(
        "__shared__ float scalar[1];",
        "__shared__ float scalar[1];\n"
        "  __shared__ float panel_coefficients[16];",
        1,
    )
    source = source.replace(
        "basis[base + (long long)row * N + step] = q_current;",
        "basis[base + (long long)step * N + row] = q_current;",
        1,
    )
    old = '''    const float norm2 = block_sum(work * work, partial, scalar);
    const float beta = sqrtf(fmaxf(norm2, 1.0e-30f));
'''
    if old not in source:
        raise RuntimeError("Lanczos residual template changed")
    source = source.replace(old, CHECKPOINT_REORTH, 1)
    source = source.replace(
        "e553_band512_full_lanczos_b16", name, 1
    )
    source = source.replace("REORTH_PASSES", "1")
    source = source.replace("REORTH_INTERVAL", str(interval))
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(matrix: torch.Tensor, interval: int):
    basis_transposed = torch.empty_like(matrix)
    tridiagonal = torch.zeros_like(matrix)
    corrections = torch.empty(
        (matrix.shape[0], 512), device=matrix.device, dtype=matrix.dtype
    )
    kernel(interval).launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, basis_transposed, tridiagonal, corrections),
    )
    return basis_transposed, tridiagonal, corrections


@torch.no_grad()
def solve(matrix: torch.Tensor, interval: int):
    basis_transposed, tridiagonal, corrections = reduce(matrix, interval)
    vectors = torch.empty_like(matrix)
    values = torch.empty(
        (matrix.shape[0], 512), device=matrix.device, dtype=matrix.dtype
    )
    workspace = torch.empty_like(matrix)
    sub._e187_mixed_tridiag24_kernel().launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        vectors = basis_transposed.mT @ vectors
    finally:
        torch.set_float32_matmul_precision(previous)
    return (vectors, values), (
        basis_transposed,
        tridiagonal,
        corrections,
    )


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intervals", default="2,4,8,16,32")
    parser.add_argument("--batch-limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    require_source_hash()

    seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, seed, "mixed")
    matrix = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    if args.batch_limit:
        matrix = matrix[: args.batch_limit].contiguous()
    print(
        f"expected_hash={EXPECTED_HASH} source_hash={source_hash()} "
        f"seed={seed} batch={matrix.shape[0]}",
        flush=True,
    )
    production_ms, production_samples = timed(
        lambda: production_band(matrix), args.repeats
    )
    print(
        f"production median={production_ms:.6f} "
        f"samples={production_samples}",
        flush=True,
    )
    for interval in [int(value) for value in args.intervals.split(",")]:
        reduce_ms, reduce_samples = timed(
            lambda i=interval: reduce(matrix, i), args.repeats
        )
        basis_transposed, tridiagonal, corrections = reduce(matrix, interval)
        diagnostics = basis_diagnostics(
            matrix, basis_transposed.mT, tridiagonal, corrections
        )
        solve_ms, solve_samples = timed(
            lambda i=interval: solve(matrix, i)[0], args.repeats
        )
        output, _ = solve(matrix, interval)
        print(
            f"interval={interval} reduce_median={reduce_ms:.6f} "
            f"reduce_samples={reduce_samples} "
            f"solve_median={solve_ms:.6f} "
            f"solve_samples={solve_samples} "
            f"diagnostics={diagnostics} "
            f"check={check_implementation(matrix, output)}",
            flush=True,
        )
    require_source_hash()


if __name__ == "__main__":
    main()
