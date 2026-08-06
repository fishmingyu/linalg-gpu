"""E769: fused weighted-Gram microkernel for block-secular inertia.

One CTA owns ROOT_TILE shifts.  It stages both 32-wide half-eigenvector
boundary factors once per k tile and accumulates the two 32x32 rational
Grams needed by the reduced 64x64 secular matrix.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research.e757_block_secular_cluster_repair import setup


OUTPUT = ROOT / "results/e769_secular_gram_kernel.json"


@triton.jit
def secular_gram_triton(
    factors,
    diagonal,
    shifts,
    output,
    input_precision: tl.constexpr,
):
    program = tl.program_id(0)
    half = program & 1
    root_linear = program >> 1
    matrix = root_linear // 1024
    root = root_linear - matrix * 1024
    axis = tl.arange(0, 32)
    accumulator = tl.zeros((32, 32), tl.float32)
    factor_base = matrix * (2 * 512 * 32) + half * (512 * 32)
    diagonal_base = matrix * (2 * 512) + half * 512
    shift = tl.load(shifts + matrix * 1024 + root)
    for k_base in tl.static_range(0, 512, 32):
        k = k_base + axis
        weight = tl.load(
            factors + factor_base + k[:, None] * 32 + axis[None, :]
        )
        pole = tl.load(diagonal + diagonal_base + k).to(tl.float64)
        inverse = 1.0 / (pole - shift).to(tl.float32)
        weighted = weight * inverse[:, None]
        accumulator += tl.dot(
            tl.trans(weight), weighted, input_precision=input_precision
        )
    output_base = (
        (matrix * 1024 + root) * (2 * 32 * 32)
        + half * (32 * 32)
    )
    tl.store(
        output + output_base + axis[:, None] * 32 + axis[None, :],
        accumulator,
    )


@triton.jit
def secular_gram_triton_rt4(
    factors,
    diagonal,
    shifts,
    output,
    input_precision: tl.constexpr,
):
    program = tl.program_id(0)
    half = program & 1
    tile_linear = program >> 1
    matrix = tile_linear // 256
    root_base = (tile_linear - matrix * 256) * 4
    axis = tl.arange(0, 32)
    acc0 = tl.zeros((32, 32), tl.float32)
    acc1 = tl.zeros((32, 32), tl.float32)
    acc2 = tl.zeros((32, 32), tl.float32)
    acc3 = tl.zeros((32, 32), tl.float32)
    factor_base = matrix * (2 * 512 * 32) + half * (512 * 32)
    diagonal_base = matrix * (2 * 512) + half * 512
    shift0 = tl.load(shifts + matrix * 1024 + root_base)
    shift1 = tl.load(shifts + matrix * 1024 + root_base + 1)
    shift2 = tl.load(shifts + matrix * 1024 + root_base + 2)
    shift3 = tl.load(shifts + matrix * 1024 + root_base + 3)
    for k_base in tl.static_range(0, 512, 32):
        k = k_base + axis
        weight = tl.load(
            factors + factor_base + k[:, None] * 32 + axis[None, :]
        )
        pole = tl.load(diagonal + diagonal_base + k).to(tl.float64)
        inv0 = 1.0 / (pole - shift0).to(tl.float32)
        inv1 = 1.0 / (pole - shift1).to(tl.float32)
        inv2 = 1.0 / (pole - shift2).to(tl.float32)
        inv3 = 1.0 / (pole - shift3).to(tl.float32)
        transpose = tl.trans(weight)
        acc0 += tl.dot(
            transpose, weight * inv0[:, None],
            input_precision=input_precision,
        )
        acc1 += tl.dot(
            transpose, weight * inv1[:, None],
            input_precision=input_precision,
        )
        acc2 += tl.dot(
            transpose, weight * inv2[:, None],
            input_precision=input_precision,
        )
        acc3 += tl.dot(
            transpose, weight * inv3[:, None],
            input_precision=input_precision,
        )
    local = axis[:, None] * 32 + axis[None, :]
    base = (
        (matrix * 1024 + root_base) * (2 * 32 * 32)
        + half * (32 * 32)
    )
    stride = 2 * 32 * 32
    tl.store(output + base + local, acc0)
    tl.store(output + base + stride + local, acc1)
    tl.store(output + base + 2 * stride + local, acc2)
    tl.store(output + base + 3 * stride + local, acc3)


SOURCE = r'''#include <cuda_runtime.h>

template<int ROOT_TILE>
__device__ __forceinline__ void body(
    const float* __restrict__ factors,
    const float* __restrict__ diagonal,
    const float* __restrict__ shifts,
    float* __restrict__ output,
    int batch_count) {
  constexpr int N = 512;
  constexpr int R = 32;
  constexpr int ROOTS = 1024;
  constexpr int ELEMENTS = 2 * R * R;
  constexpr int K_TILE = 32;
  const int root_tiles = (ROOTS + ROOT_TILE - 1) / ROOT_TILE;
  const int matrix = blockIdx.x / root_tiles;
  const int root_base = (blockIdx.x - matrix * root_tiles) * ROOT_TILE;
  if (matrix >= batch_count) return;
  const int tid = threadIdx.x;
  __shared__ float weight[2][K_TILE][R + 1];
  __shared__ float pole[2][K_TILE];
  float accum[ELEMENTS / 256][ROOT_TILE];
  #pragma unroll
  for (int item = 0; item < ELEMENTS / 256; ++item)
    #pragma unroll
    for (int root = 0; root < ROOT_TILE; ++root)
      accum[item][root] = 0.0f;

  const long long factor_base = (long long)matrix * 2 * N * R;
  const long long diagonal_base = (long long)matrix * 2 * N;
  #pragma unroll 1
  for (int k_base = 0; k_base < N; k_base += K_TILE) {
    for (int index = tid; index < 2 * K_TILE * R; index += 256) {
      const int half = index / (K_TILE * R);
      const int local = index - half * K_TILE * R;
      const int k = local / R;
      const int column = local - k * R;
      weight[half][k][column] = factors[
          factor_base + (long long)half * N * R
          + (k_base + k) * R + column];
    }
    if (tid < 2 * K_TILE) {
      const int half = tid / K_TILE;
      const int k = tid - half * K_TILE;
      pole[half][k] = diagonal[
          diagonal_base + half * N + k_base + k];
    }
    __syncthreads();

    #pragma unroll
    for (int item = 0; item < ELEMENTS / 256; ++item) {
      const int element = tid + item * 256;
      const int half = element / (R * R);
      const int local = element - half * R * R;
      const int row = local / R;
      const int column = local - row * R;
      #pragma unroll
      for (int k = 0; k < K_TILE; ++k) {
        const float product = weight[half][k][row]
                            * weight[half][k][column];
        #pragma unroll
        for (int root = 0; root < ROOT_TILE; ++root) {
          const int root_index = root_base + root;
          const float shift = root_index < ROOTS
              ? shifts[(long long)matrix * ROOTS + root_index] : 0.0f;
          const float inverse = root_index < ROOTS
              ? 1.0f / (pole[half][k] - shift) : 0.0f;
          accum[item][root] = fmaf(product, inverse, accum[item][root]);
        }
      }
    }
    __syncthreads();
  }

  #pragma unroll
  for (int item = 0; item < ELEMENTS / 256; ++item) {
    const int element = tid + item * 256;
    #pragma unroll
    for (int root = 0; root < ROOT_TILE; ++root) {
      const int root_index = root_base + root;
      if (root_index < ROOTS) output[
          ((long long)matrix * ROOTS + root_index) * ELEMENTS + element
      ] = accum[item][root];
    }
  }
}

extern "C" __global__ __launch_bounds__(256, 1)
void secular_gram_rt2(
    const float* f, const float* d, const float* s, float* o, int b) {
  body<2>(f, d, s, o, b);
}

extern "C" __global__ __launch_bounds__(256, 1)
void secular_gram_rt4(
    const float* f, const float* d, const float* s, float* o, int b) {
  body<4>(f, d, s, o, b);
}
'''


@torch.no_grad()
def main():
    exact, native, dense, panels, band, q0, q1, l0, l1, coupling = setup()
    count = band.shape[0]
    factor0 = q0[:, 480:512, :].transpose(1, 2).contiguous()
    corner = band[:, 480:512, 512:544]
    factor1 = torch.bmm(
        q1[:, :32, :].transpose(1, 2), corner.transpose(1, 2)
    ).contiguous()
    factors = torch.stack((factor0, factor1), dim=1).contiguous()
    diagonal = torch.stack((l0, l1), dim=1).contiguous()
    coordinate = torch.linspace(0.0, 1.0, 1024, device=band.device)
    lower = diagonal.amin(dim=(1, 2)) - 0.25
    upper = diagonal.amax(dim=(1, 2)) + 0.25
    shifts = (
        lower[:, None] * (1.0 - coordinate[None])
        + upper[:, None] * coordinate[None]
    ).contiguous()
    shifts64 = shifts.double().contiguous()
    output = torch.empty(
        (count, 1024, 2, 32, 32), device=band.device
    )

    rows = []
    for root_tile, name in ((2, "secular_gram_rt2"), (4, "secular_gram_rt4")):
        image = sub._fast_nvrtc_compile(SOURCE, name)
        kernel = sub.CUDAKernel(image, name)
        grid = (count * ((1024 + root_tile - 1) // root_tile), 1, 1)
        for _ in range(3):
            kernel.launch(
                grid, (256, 1, 1),
                (factors, diagonal, shifts, output, count),
            )
        torch.cuda.synchronize()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(20):
            begin.record()
            kernel.launch(
                grid, (256, 1, 1),
                (factors, diagonal, shifts, output, count),
            )
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end))

        matrix = 0
        roots = torch.tensor([17, 511, 1001], device=band.device)
        reference = []
        for root in roots.tolist():
            local = []
            for half in range(2):
                inverse = 1.0 / (
                    diagonal[matrix, half] - shifts[matrix, root]
                )
                weight = factors[matrix, half]
                local.append(weight.mT @ (inverse[:, None] * weight))
            reference.append(torch.stack(local))
        reference = torch.stack(reference)
        observed = output[matrix, roots]
        maximum_error = float((observed - reference).abs().max())
        median = float(torch.tensor(samples).median())
        rows.append({
            "root_tile": root_tile,
            "median_ms": median,
            "minimum_ms": min(samples),
            "maximum_ms": max(samples),
            "maximum_abs_error": maximum_error,
            "projected_38_iterations_ms": 38.0 * median,
        })
        print(rows[-1], flush=True)

    triton_grid = (count * 1024 * 2,)
    for precision in ("ieee", "tf32", "tf32x3"):
        for _ in range(3):
            secular_gram_triton[triton_grid](
                factors, diagonal, shifts64, output,
                input_precision=precision,
                num_warps=8,
                num_stages=2,
            )
        torch.cuda.synchronize()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(20):
            begin.record()
            secular_gram_triton[triton_grid](
                factors, diagonal, shifts64, output,
                input_precision=precision,
                num_warps=8,
                num_stages=2,
            )
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end))
        matrix = 0
        roots = torch.tensor([17, 511, 1001], device=band.device)
        reference = []
        for root in roots.tolist():
            local = []
            for half in range(2):
                inverse = 1.0 / (
                    diagonal[matrix, half].double()
                    - shifts64[matrix, root]
                )
                weight = factors[matrix, half].double()
                local.append(weight.mT @ (inverse[:, None] * weight))
            reference.append(torch.stack(local))
        reference = torch.stack(reference)
        observed = output[matrix, roots].double()
        maximum_error = float((observed - reference).abs().max())
        median = float(torch.tensor(samples).median())
        row = {
            "implementation": "triton",
            "precision": precision,
            "median_ms": median,
            "minimum_ms": min(samples),
            "maximum_ms": max(samples),
            "maximum_abs_error": maximum_error,
            "projected_22_equivalent_iterations_ms": 22.0 * median,
        }
        rows.append(row)
        print(row, flush=True)

    triton_rt4_grid = (count * 256 * 2,)
    for precision in ("ieee", "tf32", "tf32x3"):
        for _ in range(3):
            secular_gram_triton_rt4[triton_rt4_grid](
                factors, diagonal, shifts64, output,
                input_precision=precision,
                num_warps=8,
                num_stages=2,
            )
        torch.cuda.synchronize()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        samples = []
        for _ in range(20):
            begin.record()
            secular_gram_triton_rt4[triton_rt4_grid](
                factors, diagonal, shifts64, output,
                input_precision=precision,
                num_warps=8,
                num_stages=2,
            )
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end))
        matrix = 0
        roots = torch.tensor([17, 511, 1001], device=band.device)
        reference = []
        for root in roots.tolist():
            local = []
            for half in range(2):
                inverse = 1.0 / (
                    diagonal[matrix, half].double()
                    - shifts64[matrix, root]
                )
                weight = factors[matrix, half].double()
                local.append(weight.mT @ (inverse[:, None] * weight))
            reference.append(torch.stack(local))
        reference = torch.stack(reference)
        observed = output[matrix, roots].double()
        median = float(torch.tensor(samples).median())
        row = {
            "implementation": "triton_rt4",
            "precision": precision,
            "median_ms": median,
            "minimum_ms": min(samples),
            "maximum_ms": max(samples),
            "maximum_abs_error": float(
                (observed - reference).abs().max()
            ),
            "projected_22_equivalent_iterations_ms": 22.0 * median,
        }
        rows.append(row)
        print(row, flush=True)

    result = {
        "experiment": "E769 block-secular weighted-Gram CUDA microkernel",
        "batch": count,
        "rows": rows,
        "decision": "ADVANCE" if min(
            row.get("projected_22_equivalent_iterations_ms", 1.0e9)
            for row in rows
        ) < 25.0 else "NO_GO_SCALAR_KERNEL",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
