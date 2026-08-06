"""Warp-panel residual reorthogonalization for native-band Lanczos.

E578 established that full residual MGS preserves both the basis and the
Lanczos relation, but its one-column-at-a-time block reductions cost about
70 ms.  This variant assigns one previous basis column to each of the CTA's
16 warps.  A panel therefore computes 16 projection coefficients at once,
then all 512 threads update their residual row from shared coefficients.

Within each pass this is block MGS across panels and classical GS within a
16-column panel.  A second pass provides the usual CGS2 stability option.
No auxiliary CUDA stream is used.
"""

from __future__ import annotations

import argparse
import functools
import statistics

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


BLOCKED_REORTH = r'''
    float correction_l1 = 0.0f;
    if (step + 1 < N) {
      #pragma unroll 1
      for (int pass = 0; pass < REORTH_PASSES; ++pass) {
        #pragma unroll 1
        for (int panel = 0; panel <= step; panel += 16) {
          // q_shared is no longer needed for A*q after work has formed.  It
          // becomes the shared residual so each warp can reduce all 512 rows.
          q_shared[row] = work;
          __syncthreads();
          const int warp = row >> 5;
          const int lane = row & 31;
          const int column = panel + warp;
          float coefficient = 0.0f;
          if (column <= step) {
            #pragma unroll 1
            for (int source_row = lane; source_row < N; source_row += 32) {
              coefficient = fmaf(
                  q_shared[source_row],
                  basis[base + (long long)source_row * N + column],
                  coefficient);
            }
            coefficient = warp_sum(coefficient);
          }
          if (lane == 0)
            panel_coefficients[warp] = coefficient;
          __syncthreads();
          const int width = min(16, step + 1 - panel);
          #pragma unroll
          for (int offset = 0; offset < 16; ++offset) {
            if (offset < width) {
              work = fmaf(
                  -panel_coefficients[offset],
                  basis[base + (long long)row * N + panel + offset],
                  work);
            }
          }
          if (row == 0) {
            #pragma unroll
            for (int offset = 0; offset < 16; ++offset)
              if (offset < width)
                correction_l1 += fabsf(panel_coefficients[offset]);
          }
        }
      }
    }
    const float norm2 = block_sum(work * work, partial, scalar);
    const float beta = sqrtf(fmaxf(norm2, 1.0e-30f));
    if (row == 0)
      corrections[(long long)batch * N + step] = correction_l1;
'''


@functools.cache
def kernel(passes: int):
    if passes not in (1, 2):
        raise ValueError(passes)
    name = f"e579_band512_block_mgs16_p{passes}"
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
    old = '''    const float norm2 = block_sum(work * work, partial, scalar);
    const float beta = sqrtf(fmaxf(norm2, 1.0e-30f));
'''
    if old not in source:
        raise RuntimeError("Lanczos residual template changed")
    source = source.replace(old, BLOCKED_REORTH, 1)
    source = source.replace(
        "e553_band512_full_lanczos_b16", name, 1
    )
    source = source.replace("REORTH_PASSES", str(passes))
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(matrix: torch.Tensor, passes: int):
    basis = torch.empty_like(matrix)
    tridiagonal = torch.zeros_like(matrix)
    corrections = torch.empty(
        (matrix.shape[0], 512), device=matrix.device, dtype=matrix.dtype
    )
    kernel(passes).launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, basis, tridiagonal, corrections),
    )
    return basis, tridiagonal, corrections


@torch.no_grad()
def solve(
    matrix: torch.Tensor,
    passes: int,
    *,
    repair: bool,
    matmul_precision: str,
    polar_steps: int,
):
    basis, tridiagonal, corrections = reduce(matrix, passes)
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
    torch.set_float32_matmul_precision(matmul_precision)
    try:
        vectors = basis @ vectors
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
    return (vectors, values), (basis, tridiagonal, corrections)


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--passes", default="1,2")
    parser.add_argument("--batch-limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--finishes",
        default="repair-high-polar1,repair-highest-polar0",
    )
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

    finishes = []
    for finish in args.finishes.split(","):
        repair_name, precision, polar_name = finish.split("-")
        finishes.append(
            (
                finish,
                repair_name == "repair",
                precision,
                int(polar_name.removeprefix("polar")),
            )
        )
    for passes in [int(value) for value in args.passes.split(",")]:
        reduce_ms, reduce_samples = timed(
            lambda p=passes: reduce(matrix, p), args.repeats
        )
        basis, tridiagonal, corrections = reduce(matrix, passes)
        diagnostics = basis_diagnostics(
            matrix, basis, tridiagonal, corrections
        )
        print(
            f"passes={passes} reduce_median={reduce_ms:.6f} "
            f"reduce_samples={reduce_samples} diagnostics={diagnostics}",
            flush=True,
        )
        for finish, repair, precision, polar_steps in finishes:
            function = lambda p=passes, r=repair, q=precision, s=polar_steps: solve(
                matrix,
                p,
                repair=r,
                matmul_precision=q,
                polar_steps=s,
            )[0]
            solve_ms, solve_samples = timed(function, args.repeats)
            output = function()
            print(
                f"passes={passes} finish={finish} "
                f"solve_median={solve_ms:.6f} "
                f"solve_samples={solve_samples} "
                f"check={check_implementation(matrix, output)}",
                flush=True,
            )
    require_source_hash()


if __name__ == "__main__":
    main()
