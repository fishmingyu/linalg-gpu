"""Tensor-core reflector chain for the cluster4 n1024 B32 chase."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e300_exact1024_band32 import tridiag_solve
from research.e437_exact1024_cluster4 import exact35
from research.e439_sparse_wy1024_tiling import complete_replay
from utils import clear_l2_cache


NAME = "e456_band32_n1024_cluster4_wmma_chain"

WMMA_HELPER = r'''
__device__ __forceinline__ void wmma_matvec32(
    const float* matrix,
    int leading_dimension,
    const float* vector,
    float* b_stage,
    float* c_stage,
    float* output) {
  const int lane = threadIdx.x & 31;
  for (int index = lane; index < 4 * 8 * 16; index += 32) {
    const int k_block = index / (8 * 16);
    const int within = index - k_block * 8 * 16;
    const int k = within & 7;
    b_stage[index] = vector[k_block * 8 + k];
  }
  __syncwarp();

  {
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> result;
    wmma::fill_fragment(result, 0.0f);
    #pragma unroll
    for (int k_block = 0; k_block < 4; ++k_block) {
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::col_major> b;
      wmma::load_matrix_sync(
          a, matrix + k_block * 8, leading_dimension);
      wmma::load_matrix_sync(b, b_stage + k_block * 8 * 16, 8);
      wmma::mma_sync(result, a, b, result);
    }
    wmma::store_matrix_sync(c_stage, result, 16, wmma::mem_row_major);
  }
  {
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> result;
    wmma::fill_fragment(result, 0.0f);
    #pragma unroll
    for (int k_block = 0; k_block < 4; ++k_block) {
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> a;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::col_major> b;
      wmma::load_matrix_sync(
          a, matrix + 16 * leading_dimension + k_block * 8,
          leading_dimension);
      wmma::load_matrix_sync(b, b_stage + k_block * 8 * 16, 8);
      wmma::mma_sync(result, a, b, result);
    }
    wmma::store_matrix_sync(
        c_stage + 16 * 16, result, 16, wmma::mem_row_major);
  }
  __syncwarp();
  output[lane] = lane < 16
      ? c_stage[lane * 16]
      : c_stage[16 * 16 + (lane - 16) * 16];
  __syncwarp();
}
'''


GENERATION = r'''        // Generate v_0 directly from the target band column.
        if (warp == 0) {
            const int length = min(bandwidth, n - first_support);
            float x = lane < length ? matrices[
                matrix_base + (long long)(first_support + lane) * n
                + output_column] : 0.0f;
            float norm2 = warp_sum(x * x);
            float alpha = lane == 0
                ? (x >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
            alpha = __shfl_sync(0xffffffffu, alpha, 0);
            if (lane == 0) x -= alpha;
            norm2 = warp_sum(x * x);
            float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                ? rsqrtf(norm2) : 0.0f;
            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
            x *= inverse_norm;
            vectors[0][lane] = x;
            if (rank == 0) {
                const long long destination = reflector_base
                    + (long long)output_column * max_blocks * storage_band;
                reflectors[destination + lane] = x;
            }

            // The chain is warp-resident.  WMMA forms every 32x32 matvec;
            // FP32 warp reductions retain the authoritative reflector norm.
            for (int block = 1; block < block_count; ++block) {
                const int previous_start =
                    first_support + (block - 1) * bandwidth;
                const int support_start = previous_start + bandwidth;
                const int block_length = min(bandwidth, n - support_start);
                right_projection[lane] = (lane == 0 ? 1.0f : 0.0f)
                    - 2.0f * vectors[block - 1][lane]
                        * vectors[block - 1][0];
                __syncwarp();
                if (block_length == bandwidth) {
                    wmma_matvec32(
                        matrices + matrix_base
                            + (long long)support_start * n + previous_start,
                        n,
                        right_projection,
                        wmma_b,
                        wmma_c,
                        vectors[block]);
                } else {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 32; ++j)
                        if (lane < block_length)
                            dot = fmaf(
                                matrices[matrix_base
                                    + (long long)(support_start + lane) * n
                                    + previous_start + j],
                                right_projection[j],
                                dot);
                    vectors[block][lane] = dot;
                    __syncwarp();
                }
                float next_x = lane < block_length
                    ? vectors[block][lane] : 0.0f;
                norm2 = warp_sum(next_x * next_x);
                alpha = lane == 0
                    ? (next_x >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2))
                    : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) next_x -= alpha;
                norm2 = warp_sum(next_x * next_x);
                inverse_norm = lane == 0 && norm2 > 1.0e-40f
                    ? rsqrtf(norm2) : 0.0f;
                inverse_norm = __shfl_sync(
                    0xffffffffu, inverse_norm, 0);
                next_x *= inverse_norm;
                vectors[block][lane] = next_x;
                if (rank == 0) {
                    const long long destination = reflector_base
                        + ((long long)output_column * max_blocks + block)
                            * storage_band;
                    reflectors[destination + lane] = next_x;
                }
                __syncwarp();
            }
        }

'''


def source() -> str:
    result = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 4;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    result = result.replace(
        "#include <cuda_runtime.h>",
        "#include <cuda_runtime.h>\n#include <mma.h>\nusing namespace nvcuda;",
        1,
    )
    extern = result.index('extern "C"')
    result = result[:extern] + WMMA_HELPER + "\n" + result[extern:]
    result = result.replace(
        "    __shared__ float scalar;",
        "    __shared__ float scalar;\n"
        "    __shared__ __align__(32) float wmma_b[4 * 8 * 16];\n"
        "    __shared__ __align__(32) float wmma_c[2 * 16 * 16];",
        1,
    )
    begin = result.index("        // Generate v_0 directly")
    end = result.index(
        "        // Only rank 0 owns the prefix row/column.", begin
    )
    return result[:begin] + GENERATION + result[end:]


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def reduce(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function, repeats=7):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def exact(matrix: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    vectors, values = tridiag_solve(tridiagonal, steps=30)
    vectors = complete_replay(vectors, reflectors, 32, 2, 2)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


@torch.no_grad()
def main():
    matrix = exact35()
    band, _ = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=False
    )
    median, samples = timed(lambda: reduce(band))
    tridiagonal, _ = reduce(band)
    outside = tridiagonal.clone()
    rows = torch.arange(1024, device=matrix.device)[:, None]
    columns = torch.arange(1024, device=matrix.device)[None, :]
    outside.masked_fill_((rows - columns).abs() <= 1, 0.0)
    print(
        f"reduction median={median:.4f} samples={samples} "
        f"outside_max={float(outside.abs().amax()):.6g}",
        flush=True,
    )
    complete_median, complete_samples = timed(lambda: exact(matrix), repeats=5)
    output = exact(matrix)
    print(
        f"complete median={complete_median:.4f} samples={complete_samples} "
        f"check={check_implementation(matrix, output)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
