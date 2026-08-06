"""One-kernel block triangular solve for the E084 rank-512 CQR.

The production implementation launches a rank-256 solve, materializes the
Schur RHS with baddbmm, then launches a second rank-256 solve.  This prototype
walks the full block-lower factor in one 512-column panel recurrence, keeping
the 32-row RHS tile resident in shared memory throughout.
"""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub


NAME = "e397_right_trsm512_blockfactor_wmma_tf32x1_w4"
SHARED_BYTES = (512 * 32 + 4 * 3 * 256) * 4


def source() -> str:
    code = sub._E084_TENSOR_TRSM256_SOURCE
    code = code.replace("constexpr int N = 256;", "constexpr int N = 512;")
    code = code.replace("right_trsm256_wmma_tf32x1_w4", NAME)
    code = code.replace(
        "    const float* __restrict__ lower,\n"
        "    float* __restrict__ output,",
        "    const float* __restrict__ l00_input,\n"
        "    const float* __restrict__ l10_input,\n"
        "    const float* __restrict__ l11_input,\n"
        "    float* __restrict__ output,",
    )
    code = code.replace(
        "  const float* factor = lower + (long long)matrix_id * NN;",
        "  const float* l00 = l00_input + (long long)matrix_id * 256 * 256;\n"
        "  const float* l10 = l10_input + (long long)matrix_id * 256 * 256;\n"
        "  const float* l11 = l11_input + (long long)matrix_id * 256 * 256;",
    )
    helper = r'''
__device__ __forceinline__ float factor_value(
    const float* l00, const float* l10, const float* l11,
    int row, int column) {
  if (row < 256) return l00[row * 256 + column];
  if (column < 256) return l10[(row - 256) * 256 + column];
  return l11[(row - 256) * 256 + column - 256];
}

'''
    code = code.replace("extern \"C\" __global__", helper + "extern \"C\" __global__", 1)
    code = code.replace(
        "factor[column * N + k]",
        "factor_value(l00, l10, l11, column, k)",
    )
    code = code.replace(
        "factor[column * N + column]",
        "factor_value(l00, l10, l11, column, column)",
    )
    code = code.replace(
        "factor[(output_column + i) * N + panel + j]",
        "factor_value(l00, l10, l11, output_column + i, panel + j)",
    )
    return code


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def solve(matrix: torch.Tensor, factors) -> torch.Tensor:
    l00, l10, l11 = factors
    rows = matrix.shape[1]
    output = torch.empty_like(matrix)
    kernel().launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix,
            l00,
            l10,
            l11,
            output,
            matrix.shape[0],
            rows,
            512,
            0,
            0,
            rows,
            512,
            0,
        ),
        shared_mem=SHARED_BYTES,
    )
    return output

