"""Fuse the E084 block-Schur RHS update into the second rank-256 TRSM."""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub


NAME = "e398_schur_right_trsm256_wmma_tf32x1_w4"
SHARED_BYTES = sub._E084_TENSOR_TRSM256_SHARED


def source() -> str:
    code = sub._E084_TENSOR_TRSM256_SOURCE
    code = code.replace("right_trsm256_wmma_tf32x1_w4", NAME)
    code = code.replace(
        "    const float* __restrict__ lower,\n"
        "    float* __restrict__ output,",
        "    const float* __restrict__ y0_input,\n"
        "    const float* __restrict__ l10_input,\n"
        "    const float* __restrict__ lower,\n"
        "    float* __restrict__ output,",
    )
    code = code.replace(
        "  const float* factor = lower + (long long)matrix_id * NN;",
        "  const float* factor = lower + (long long)matrix_id * NN;\n"
        "  const float* y0 = y0_input + (long long)matrix_id * rows * 512;\n"
        "  const float* l10 = l10_input + (long long)matrix_id * NN;",
    )
    marker = "  #pragma unroll 1\n  for (int panel = 0; panel < N; panel += PANEL) {"
    preupdate = r'''  // Form X1 - Y0 L10.T directly in the resident RHS tile.
  #pragma unroll 1
  for (int k_panel = 0; k_panel < N; k_panel += PANEL) {
    for (int column_tile = warp; column_tile < N / 16;
         column_tile += WARPS) {
      const int output_column = column_tile * 16;
      for (int index = lane; index < TILE; index += 32) {
        const int i = index >> 4;
        const int j = index & 15;
        const float av = l10[(output_column + i) * N + k_panel + j];
        const int row0 = row_base + j;
        const int row1 = row_base + 16 + j;
        a_hi[index] = wmma::__float_to_tf32(av);
        const float bv0 = row0 < rows
            ? y0[(long long)row0 * 512 + k_panel + i] : 0.0f;
        const float bv1 = row1 < rows
            ? y0[(long long)row1 * 512 + k_panel + i] : 0.0f;
        b0_hi[index] = -wmma::__float_to_tf32(bv0);
        b1_hi[index] = -wmma::__float_to_tf32(bv1);
      }
      __syncwarp();
      wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;
      wmma::load_matrix_sync(c0, rhs + output_column * ROWS,
                             ROWS, wmma::mem_row_major);
      wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,
                             ROWS, wmma::mem_row_major);
      #pragma unroll
      for (int k0 = 0; k0 < PANEL; k0 += 8) {
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> ah;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b0h, b1h;
        wmma::load_matrix_sync(ah, a_hi + k0, 16);
        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);
        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);
        wmma::mma_sync(c0, ah, b0h, c0);
        wmma::mma_sync(c1, ah, b1h, c1);
      }
      wmma::store_matrix_sync(rhs + output_column * ROWS,
                              c0, ROWS, wmma::mem_row_major);
      wmma::store_matrix_sync(rhs + output_column * ROWS + 16,
                              c1, ROWS, wmma::mem_row_major);
    }
    __syncthreads();
  }

'''
    if marker not in code:
        raise RuntimeError("TRSM loop marker changed")
    return code.replace(marker, preupdate + marker, 1)


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def solve(matrix: torch.Tensor, factors) -> torch.Tensor:
    l00, l10, l11 = factors
    rows = matrix.shape[1]
    output = torch.empty(
        (matrix.shape[0], rows, 512),
        device=matrix.device,
        dtype=matrix.dtype,
    )
    sub._e084_trsm256_tensor_strided(
        matrix,
        l00,
        source_rows=rows,
        source_columns=512,
        row_offset=0,
        column_offset=0,
        rows=rows,
        destination=output,
        destination_column_offset=0,
    )
    kernel().launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix,
            output,
            l10,
            l11,
            output,
            matrix.shape[0],
            rows,
            512,
            0,
            256,
            rows,
            512,
            256,
        ),
        shared_mem=SHARED_BYTES,
    )
    return output

