"""Wide-panel sweep for transposed persistent-CTA Lanczos reorth.

E580 made all Q accesses coalesced, but a 16-column panel still executes two
CTA barriers per panel.  Here each of 16 warps owns multiple columns, allowing
panels up to the complete 512-column prefix.  This exposes the synchronization
versus CGS-panel-stability frontier on B200.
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


WIDE_REORTH = r'''
    float correction_l1 = 0.0f;
    if (step + 1 < N) {
      #pragma unroll 1
      for (int panel = 0; panel <= step; panel += REORTH_PANEL) {
        q_shared[row] = work;
        __syncthreads();
        const int warp = row >> 5;
        const int lane = row & 31;
        #pragma unroll 1
        for (int group = 0; group < REORTH_PANEL / 16; ++group) {
          const int offset = warp + 16 * group;
          const int column = panel + offset;
          float coefficient = 0.0f;
          if (column <= step) {
            #pragma unroll 1
            for (int source_row = lane; source_row < N; source_row += 32) {
              coefficient = fmaf(
                  q_shared[source_row],
                  basis[base + (long long)column * N + source_row],
                  coefficient);
            }
            coefficient = warp_sum(coefficient);
          }
          if (lane == 0)
            panel_coefficients[offset] = coefficient;
        }
        __syncthreads();
        const int width = min(REORTH_PANEL, step + 1 - panel);
        #pragma unroll 1
        for (int offset = 0; offset < REORTH_PANEL; ++offset) {
          if (offset < width) {
            work = fmaf(
                -panel_coefficients[offset],
                basis[base + (long long)(panel + offset) * N + row],
                work);
          }
        }
        if (row == 0) {
          #pragma unroll 1
          for (int offset = 0; offset < REORTH_PANEL; ++offset)
            if (offset < width)
              correction_l1 += fabsf(panel_coefficients[offset]);
        }
      }
    }
    const float norm2 = block_sum(work * work, partial, scalar);
    const float beta = sqrtf(fmaxf(norm2, 1.0e-30f));
    if (row == 0)
      corrections[(long long)batch * N + step] = correction_l1;
'''


@functools.cache
def kernel(panel: int):
    if panel not in (16, 32, 64, 128, 256, 512):
        raise ValueError(panel)
    name = f"e581_band512_qt_cgs_panel{panel}"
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
        "  __shared__ float panel_coefficients[512];",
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
    source = source.replace(old, WIDE_REORTH, 1)
    source = source.replace(
        "e553_band512_full_lanczos_b16", name, 1
    )
    source = source.replace("REORTH_PANEL", str(panel))
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(matrix: torch.Tensor, panel: int):
    basis_transposed = torch.empty_like(matrix)
    tridiagonal = torch.zeros_like(matrix)
    corrections = torch.empty(
        (matrix.shape[0], 512), device=matrix.device, dtype=matrix.dtype
    )
    kernel(panel).launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, basis_transposed, tridiagonal, corrections),
    )
    return basis_transposed, tridiagonal, corrections


@torch.no_grad()
def solve(matrix: torch.Tensor, panel: int):
    basis_transposed, tridiagonal, corrections = reduce(matrix, panel)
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
    parser.add_argument("--panels", default="32,64,128,256,512")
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
    for panel in [int(value) for value in args.panels.split(",")]:
        reduce_ms, reduce_samples = timed(
            lambda p=panel: reduce(matrix, p), args.repeats
        )
        basis_transposed, tridiagonal, corrections = reduce(matrix, panel)
        diagnostics = basis_diagnostics(
            matrix, basis_transposed.mT, tridiagonal, corrections
        )
        solve_ms, solve_samples = timed(
            lambda p=panel: solve(matrix, p)[0], args.repeats
        )
        output, _ = solve(matrix, panel)
        print(
            f"panel={panel} reduce_median={reduce_ms:.6f} "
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
