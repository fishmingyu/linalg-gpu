"""Temporary GPU3 WMMA replay experiments; never imported by submission."""

from __future__ import annotations

import statistics

import torch

import submission as s
from reference import check_implementation, generate_input


NAME = "gpu3_b32_back_wmma16_x1"
SOURCE = r'''
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;

constexpr int N = 512;
constexpr int RANK = 32;
constexpr int BLOCKS = 16;
constexpr int COLS = 16;
constexpr int PITCH = 17;
constexpr int WARPS = 16;

extern "C" __global__ __launch_bounds__(512, 1)
void gpu3_b32_back_wmma16_x1(
    const float* __restrict__ input,
    float* __restrict__ output,
    const float* __restrict__ reflectors) {
  const int matrix = blockIdx.x >> 5;
  const int tile_id = blockIdx.x & 31;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long qb = (long long)matrix * N * N;
  const long long rb = (long long)matrix * N * BLOCKS * 64;

  extern __shared__ __align__(32) float storage[];
  float* q = storage;                         // [512,17]
  float* stage = q + N * PITCH;
  float* a = stage + warp * (128 + 128 + 256);
  float* b = a + 128;
  float* c = b + 128;

  for (int index = tid; index < N * COLS; index += blockDim.x) {
    const int row = index >> 4;
    const int col = index & 15;
    q[row * PITCH + col] =
        input[qb + (long long)row * N + tile_id * COLS + col];
  }
  __syncthreads();

  for (int column = N - 3; column >= 0; --column) {
    const int remaining = N - column - 2;
    const int count = (remaining + RANK - 1) / RANK;
    if (warp < count) {
      const int support = column + 1 + warp * RANK;
      const int length = min(RANK, N - support);
      wmma::fragment<wmma::accumulator, 16, 16, 8, float> accumulator;
      wmma::fill_fragment(accumulator, 0.0f);

      #pragma unroll
      for (int k0 = 0; k0 < RANK; k0 += 8) {
        for (int index = lane; index < 128; index += 32) {
          const int row = index >> 3;
          const int k = index & 7;
          a[index] = row == 0 && k0 + k < length
              ? reflectors[rb + ((long long)column * BLOCKS + warp) * 64
                           + k0 + k]
              : 0.0f;
          const int bk = index >> 4;
          const int col = index & 15;
          b[index] = k0 + bk < length
              ? q[(support + k0 + bk) * PITCH + col]
              : 0.0f;
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> af;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> bf;
        wmma::load_matrix_sync(af, a, 8);
        wmma::load_matrix_sync(bf, b, 16);
        wmma::mma_sync(accumulator, af, bf, accumulator);
      }
      wmma::store_matrix_sync(c, accumulator, 16, wmma::mem_row_major);
      __syncwarp();

      const float v = lane < length
          ? reflectors[rb + ((long long)column * BLOCKS + warp) * 64 + lane]
          : 0.0f;
      if (lane < length) {
        #pragma unroll
        for (int col = 0; col < COLS; ++col)
          q[(support + lane) * PITCH + col] =
              fmaf(-2.0f * v, c[col],
                   q[(support + lane) * PITCH + col]);
      }
    }
    __syncthreads();
  }

  for (int index = tid; index < N * COLS; index += blockDim.x) {
    const int row = index >> 4;
    const int col = index & 15;
    output[qb + (long long)row * N + tile_id * COLS + col] =
        q[row * PITCH + col];
  }
}
'''


def kernel():
    return s.CUDAKernel(s._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def replay(q, reflectors):
    output = torch.empty_like(q)
    shared = (512 * 17 + 16 * (128 + 128 + 256)) * 4
    kernel().launch(
        (q.shape[0] * 32, 1, 1), (512, 1, 1),
        (q, output, reflectors), shared_mem=shared,
    )
    return output


def timed(fn, rounds=12):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    values = []
    for _ in range(rounds):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = fn()
        end.record()
        torch.cuda.synchronize()
        values.append(begin.elapsed_time(end))
        del result
    return statistics.median(values), min(values), values


def main():
    data = generate_input(640, 512, 2, 770043, "mixed")
    masks = s.mixed_profile_masks(data)
    dense_mask = masks["lowrank"] | masks["spectrum"]
    dense = data[dense_mask].contiguous()
    band = data[masks["band"]].contiguous()
    reduced, panels = s.dense_to_band32(dense, precision="tf32x3")
    common = torch.cat((reduced, band), dim=0)
    tridiagonal, reflectors = s._e095_band32_reduce(common)
    q = torch.empty_like(common)
    values = torch.empty((common.shape[0], 512), device=data.device)
    workspace = torch.empty_like(common)
    s._tridiag_twisted512_kernel().launch(
        (common.shape[0], 1, 1), (512, 1, 1),
        (tridiagonal, q, values, workspace),
    )
    torch.cuda.synchronize()
    current = s._e095_band32_backtransform(q, reflectors)
    candidate = replay(q, reflectors)
    torch.cuda.synchronize()
    print("difference", float((candidate-current).abs().max()),
          float((candidate-current).abs().mean()))
    print("current", timed(lambda: s._e095_band32_backtransform(q, reflectors)))
    print("wmma", timed(lambda: replay(q, reflectors)))

    # The replay alone is an orthogonal transform, so compare its drift before
    # spending time on the complete mixed pipeline.
    for name, output in (("current", current), ("wmma", candidate)):
        gram = output.double().mT @ output.double()
        residual = torch.linalg.matrix_norm(
            gram - q.double().mT @ q.double(), ord=1, dim=(-2, -1)
        ).amax()
        print(name, "replay_gram_delta", float(residual))


if __name__ == "__main__":
    main()
