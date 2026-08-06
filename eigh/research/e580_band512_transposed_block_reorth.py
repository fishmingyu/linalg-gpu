"""Column-major-Q follow-up to E579's stable panel residual reorth.

E579 proved that one block-MGS pass is sufficient for strict correctness, but
kept Q in the final row-major matrix layout.  A fixed basis column was then a
2 KiB-strided load during every reorthogonalization dot product.  This variant
stores Q-transpose as ``[step, row]`` throughout the persistent CTA.  Both the
warp-panel dot and the all-row residual update become coalesced; the final
GEMM consumes the transpose view directly and needs no materialized copy.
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
from research.e579_band512_blocked_reorth import BLOCKED_REORTH


TRANSPOSED_REORTH = BLOCKED_REORTH.replace(
    "basis[base + (long long)source_row * N + column]",
    "basis[base + (long long)column * N + source_row]",
).replace(
    "basis[base + (long long)row * N + panel + offset]",
    "basis[base + (long long)(panel + offset) * N + row]",
)


@functools.cache
def kernel():
    name = "e580_band512_qt_block_mgs16_p1"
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
    source = source.replace(old, TRANSPOSED_REORTH, 1)
    source = source.replace(
        "e553_band512_full_lanczos_b16", name, 1
    )
    source = source.replace("REORTH_PASSES", "1")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(matrix: torch.Tensor):
    basis_transposed = torch.empty_like(matrix)
    tridiagonal = torch.zeros_like(matrix)
    corrections = torch.empty(
        (matrix.shape[0], 512), device=matrix.device, dtype=matrix.dtype
    )
    kernel().launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, basis_transposed, tridiagonal, corrections),
    )
    return basis_transposed, tridiagonal, corrections


@torch.no_grad()
def solve(matrix: torch.Tensor, *, repair: bool, polar_steps: int):
    basis_transposed, tridiagonal, corrections = reduce(matrix)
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
    if repair:
        vectors = sub._band16_repair_twisted512(
            vectors, values, gap=1.0e-4
        )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        vectors = basis_transposed.mT @ vectors
        if polar_steps:
            identity = torch.eye(512, device=matrix.device).expand(
                matrix.shape[0], -1, -1
            )
            for _ in range(polar_steps):
                gram = vectors.mT @ vectors
                gram.mul_(-0.5)
                gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
                vectors = vectors @ gram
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
    parser.add_argument("--batch-limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--polar-steps", type=int, default=0)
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
    production_output = production_band(matrix)
    print(
        f"production median={production_ms:.6f} "
        f"samples={production_samples} "
        f"check={check_implementation(matrix, production_output)}",
        flush=True,
    )

    # Bind the matrix explicitly so the generic timing helper sees a no-arg
    # callable, matching the other research screens.
    reduce_ms, reduce_samples = timed(
        lambda: reduce(matrix), args.repeats
    )
    basis_transposed, tridiagonal, corrections = reduce(matrix)
    diagnostics = basis_diagnostics(
        matrix, basis_transposed.mT, tridiagonal, corrections
    )
    print(
        f"reduce_median={reduce_ms:.6f} reduce_samples={reduce_samples} "
        f"diagnostics={diagnostics}",
        flush=True,
    )
    function = lambda: solve(
        matrix, repair=True, polar_steps=args.polar_steps
    )[0]
    solve_ms, solve_samples = timed(function, args.repeats)
    output = function()
    print(
        f"solve_median={solve_ms:.6f} solve_samples={solve_samples} "
        f"polar_steps={args.polar_steps} "
        f"check={check_implementation(matrix, output)}",
        flush=True,
    )
    require_source_hash()


if __name__ == "__main__":
    main()
