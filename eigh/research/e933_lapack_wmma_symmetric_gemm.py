"""E933: CUDA WMMA upper-triangle GEMM for LAPACK n512 sign products.

Every matrix in the LAPACK root sign polynomial is symmetric and all factors
are polynomials of the same input, so their products are symmetric as well.
The production bmm/baddbmm path evaluates both triangles.  This prototype
assigns one CTA to each upper 64x64 tile, computes TF32 WMMA fragments, and
mirrors the result.  The first gate is isolated throughput/numerics; it does
not modify submission.py.
"""

from __future__ import annotations

from functools import cache
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
NAME = "e933_symmetric_baddbmm512_wmma_tf32"
SOURCE = r'''
#include <cuda_runtime.h>
#include <mma.h>
namespace wmma = nvcuda::wmma;

extern "C" __global__ __launch_bounds__(256, 2)
void e933_symmetric_baddbmm512_wmma_tf32(
    const float* __restrict__ left,
    const float* __restrict__ right,
    const float* __restrict__ add,
    float* __restrict__ output,
    float alpha,
    float beta,
    float diagonal_add,
    int batch) {
  constexpr int N = 512;
  constexpr int BLOCK = 64;
  constexpr int BLOCKS = 8;
  const int matrix = (int)blockIdx.x;
  int tile = (int)blockIdx.y;
  if (matrix >= batch || tile >= 36) return;
  int block_row = 0;
  int width = BLOCKS;
  while (tile >= width) {
    tile -= width;
    ++block_row;
    --width;
  }
  const int block_col = block_row + tile;
  const int tid = (int)threadIdx.x;
  const int warp = tid >> 5;
  const long long base = (long long)matrix * N * N;

  const int fragment0 = warp;
  const int fragment1 = warp + 8;
  const int local_row0 = (fragment0 >> 2) * 16;
  const int local_col0 = (fragment0 & 3) * 16;
  const int local_row1 = (fragment1 >> 2) * 16;
  const int local_col1 = (fragment1 & 3) * 16;
  const int global_row0 = block_row * BLOCK + local_row0;
  const int global_col0 = block_col * BLOCK + local_col0;
  const int global_row1 = block_row * BLOCK + local_row1;
  const int global_col1 = block_col * BLOCK + local_col1;

  wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;
  wmma::fill_fragment(c0, 0.0f);
  wmma::fill_fragment(c1, 0.0f);
  #pragma unroll 1
  for (int k = 0; k < N; k += 8) {
    wmma::fragment<wmma::matrix_a, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> a0, a1;
    wmma::fragment<wmma::matrix_b, 16, 16, 8,
                   wmma::precision::tf32, wmma::row_major> b0, b1;
    wmma::load_matrix_sync(a0, left + base + global_row0 * N + k, N);
    wmma::load_matrix_sync(b0, right + base + k * N + global_col0, N);
    wmma::load_matrix_sync(a1, left + base + global_row1 * N + k, N);
    wmma::load_matrix_sync(b1, right + base + k * N + global_col1, N);
    wmma::mma_sync(c0, a0, b0, c0);
    wmma::mma_sync(c1, a1, b1, c1);
  }

  extern __shared__ __align__(32) float stage[];
  wmma::store_matrix_sync(
      stage + local_row0 * BLOCK + local_col0,
      c0, BLOCK, wmma::mem_row_major);
  wmma::store_matrix_sync(
      stage + local_row1 * BLOCK + local_col1,
      c1, BLOCK, wmma::mem_row_major);
  __syncthreads();

  for (int index = tid; index < BLOCK * BLOCK; index += blockDim.x) {
    const int local_row = index >> 6;
    const int local_col = index & 63;
    const int row = block_row * BLOCK + local_row;
    const int col = block_col * BLOCK + local_col;
    float product = stage[index];
    if (block_row == block_col)
      product = 0.5f * (product + stage[local_col * BLOCK + local_row]);
    float value = alpha * product;
    if (beta != 0.0f) value = fmaf(beta, add[base + row * N + col], value);
    if (row == col) value += diagonal_add;
    output[base + row * N + col] = value;
    if (block_row != block_col)
      output[base + col * N + row] = value;
  }
}
'''


@cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def candidate(
    left: torch.Tensor,
    right: torch.Tensor,
    *,
    add: torch.Tensor | None = None,
    alpha: float = 1.0,
    beta: float = 0.0,
    diagonal_add: float = 0.0,
) -> torch.Tensor:
    if left.shape != right.shape or left.shape[-2:] != (512, 512):
        raise ValueError("E933 requires paired batch x 512 x 512 inputs")
    if add is None:
        add = left
    output = torch.empty_like(left)
    kernel().launch(
        (left.shape[0], 36, 1),
        (256, 1, 1),
        (
            left,
            right,
            add,
            output,
            float(alpha),
            float(beta),
            float(diagonal_add),
            left.shape[0],
        ),
        shared_mem=64 * 64 * 4,
    )
    return output


def elapsed(function) -> float:
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(functions, pairs: int = 24):
    samples = {name: [] for name in functions}
    savings = []
    names = tuple(functions)
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names))
        local = {}
        for name in order:
            local[name] = elapsed(functions[name])
            samples[name].append(local[name])
        savings.append(local[names[0]] - local[names[1]])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "baseline_minus_candidate_ms": savings,
        "median_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    sign = data / 1.2
    torch.set_float32_matmul_precision("high")
    reference_square = sign @ sign
    candidate_square = candidate(sign, sign)
    reference_cubic = torch.baddbmm(
        sign, sign, reference_square, beta=1.5, alpha=-0.5
    )
    candidate_cubic = candidate(
        sign, candidate_square, add=sign, alpha=-0.5, beta=1.5
    )
    torch.cuda.synchronize()
    numerical = {
        "square_max_abs": float((candidate_square - reference_square).abs().max()),
        "square_relative_frobenius": float(
            torch.linalg.vector_norm(candidate_square - reference_square)
            / torch.linalg.vector_norm(reference_square)
        ),
        "cubic_max_abs": float((candidate_cubic - reference_cubic).abs().max()),
        "cubic_relative_frobenius": float(
            torch.linalg.vector_norm(candidate_cubic - reference_cubic)
            / torch.linalg.vector_norm(reference_cubic)
        ),
        "candidate_square_symmetry_max_abs": float(
            (candidate_square - candidate_square.mT).abs().max()
        ),
    }

    for _ in range(3):
        reference_square = sign @ sign
        candidate_square = candidate(sign, sign)
    torch.cuda.synchronize()
    square_timing = paired(
        {
            "torch_bmm": lambda: torch.bmm(sign, sign),
            "wmma_upper": lambda: candidate(sign, sign),
        }
    )
    baddbmm_timing = paired(
        {
            "torch_baddbmm": lambda: torch.baddbmm(
                sign, sign, reference_square, beta=1.5, alpha=-0.5
            ),
            "wmma_upper_fused": lambda: candidate(
                sign,
                reference_square,
                add=sign,
                alpha=-0.5,
                beta=1.5,
            ),
        }
    )
    result = {
        "experiment": "E933 LAPACK n512 CUDA WMMA symmetric GEMM",
        "submission_sha256": digest,
        "numerical": numerical,
        "square_timing": square_timing,
        "baddbmm_timing": baddbmm_timing,
    }
    path = ROOT / f"results/e933_lapack_wmma_symmetric_gemm_{digest[:8]}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
