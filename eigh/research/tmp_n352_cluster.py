import statistics

import torch

from reference import generate_input
import submission as s


SOURCE = r'''
#include <cuda_runtime.h>
#include <mma.h>

using namespace nvcuda;

constexpr int N = 352;
constexpr int TILE = 16;
constexpr int TILES = N / TILE;
constexpr int CLUSTER = 4;
constexpr int WARPS = 8;

__device__ __forceinline__ void cluster_sync() {
  asm volatile("fence.acq_rel.cluster;" ::: "memory");
  asm volatile("barrier.cluster.arrive.relaxed.aligned;");
  asm volatile("barrier.cluster.wait.acquire.aligned;");
}

extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(256, 1)
void n352_persistent_sign_cluster4(
    const float* __restrict__ data,
    const float* __restrict__ center,
    const float* __restrict__ radius,
    float* __restrict__ x,
    float* __restrict__ temporary,
    int batch) {
  const int cluster_rank = blockIdx.x & 3;
  const int matrix = blockIdx.x >> 2;
  if (matrix >= batch) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long base = (long long)matrix * N * N;
  __shared__ float warp_tile[WARPS][TILE * TILE];

  for (int index = cluster_rank * blockDim.x + tid;
       index < N * N; index += CLUSTER * blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    const float diagonal = row == column ? center[matrix] : 0.0f;
    x[base + index] = (data[base + index] - diagonal) / radius[matrix];
  }
  cluster_sync();

  #pragma unroll
  for (int iteration = 0; iteration < 7; ++iteration) {
    for (int tile = cluster_rank * WARPS + warp;
         tile < TILES * TILES; tile += CLUSTER * WARPS) {
      const int tile_row = tile / TILES;
      const int tile_column = tile - tile_row * TILES;
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> left;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> right;
      wmma::fragment<wmma::accumulator, 16, 16, 8, float> accumulator;
      wmma::fill_fragment(accumulator, 0.0f);
      #pragma unroll 1
      for (int k = 0; k < N; k += 8) {
        wmma::load_matrix_sync(
            left, x + base + tile_row * TILE * N + k, N);
        wmma::load_matrix_sync(
            right, x + base + k * N + tile_column * TILE, N);
        wmma::mma_sync(accumulator, left, right, accumulator);
      }
      wmma::store_matrix_sync(
          temporary + base + tile_row * TILE * N + tile_column * TILE,
          accumulator, N, wmma::mem_row_major);
    }
    cluster_sync();

    for (int tile = cluster_rank * WARPS + warp;
         tile < TILES * TILES; tile += CLUSTER * WARPS) {
      const int tile_row = tile / TILES;
      const int tile_column = tile - tile_row * TILES;
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> left;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> right;
      wmma::fragment<wmma::accumulator, 16, 16, 8, float> accumulator;
      wmma::fill_fragment(accumulator, 0.0f);
      #pragma unroll 1
      for (int k = 0; k < N; k += 8) {
        wmma::load_matrix_sync(
            left, x + base + tile_row * TILE * N + k, N);
        wmma::load_matrix_sync(
            right,
            temporary + base + k * N + tile_column * TILE,
            N);
        wmma::mma_sync(accumulator, left, right, accumulator);
      }
      wmma::store_matrix_sync(
          warp_tile[warp], accumulator, TILE, wmma::mem_row_major);
      __syncwarp();
      for (int local = lane; local < TILE * TILE; local += 32) {
        const int local_row = local >> 4;
        const int local_column = local & 15;
        const long long offset = base
            + (tile_row * TILE + local_row) * N
            + tile_column * TILE + local_column;
        x[offset] = 1.5f * x[offset] - 0.5f * warp_tile[warp][local];
      }
      __syncwarp();
    }
    cluster_sync();
  }
}
'''


def main():
    name = "n352_persistent_sign_cluster4"
    kernel = s.CUDAKernel(s._fast_nvrtc_compile(SOURCE, name), name)
    matrix = generate_input(40, 352, 1, 123456, "dense")
    stats = s._e096_fused_lanczos3(matrix)
    center = matrix.diagonal(dim1=-2, dim2=-1).mean(-1)
    radius = torch.maximum(
        (stats[1] - center).abs(), (stats[2] - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    output = torch.empty_like(matrix)
    temporary = torch.empty_like(matrix)
    for _ in range(3):
        kernel.launch(
            (160, 1, 1),
            (256, 1, 1),
            (matrix, center, radius, output, temporary, 40),
        )
        torch.cuda.synchronize()
    times = []
    for _ in range(10):
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        kernel.launch(
            (160, 1, 1),
            (256, 1, 1),
            (matrix, center, radius, output, temporary, 40),
        )
        end.record()
        end.synchronize()
        times.append(begin.elapsed_time(end))
    reference = (
        matrix
        - center[:, None, None] * torch.eye(352, device=matrix.device)
    ) / radius[:, None, None]
    for _ in range(7):
        square = reference @ reference
        reference = torch.baddbmm(
            reference, reference, square, beta=1.5, alpha=-0.5
        )
    print(
        times,
        statistics.median(times),
        (output - reference).abs().max().item(),
        (output - reference).abs().mean().item(),
        torch.isfinite(output).all().item(),
    )


if __name__ == "__main__":
    main()
