"""Register-resident direct Householder replay for the LAPACK n128 leaves."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e340_lapack_leaf_steps import reduce, solve
from utils import clear_l2_cache


NAME = "e485_n128_register_householder_replay"
SOURCE = rf'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(256, 2)
void {NAME}(
    float* __restrict__ q,
    const float* __restrict__ saved,
    int batch) {{
  constexpr int N = 128;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix >= batch) return;
  const long long base = (long long)matrix * N * N;
  #pragma unroll 1
  for (int eigen = warp; eigen < N; eigen += 8) {{
    float values[4];
    #pragma unroll
    for (int item = 0; item < 4; ++item)
      values[item] = q[base + (lane + 32 * item) * N + eigen];
    #pragma unroll 1
    for (int column = N - 3; column >= 0; --column) {{
      float vectors[4];
      float dot = 0.0f;
      #pragma unroll
      for (int item = 0; item < 4; ++item) {{
        const int row = lane + 32 * item;
        const float value = row > column
            ? saved[base + column * N + row] : 0.0f;
        vectors[item] = value;
        dot = fmaf(value, values[item], dot);
      }}
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        dot += __shfl_down_sync(0xffffffffu, dot, offset);
      dot = 2.0f * __shfl_sync(0xffffffffu, dot, 0);
      #pragma unroll
      for (int item = 0; item < 4; ++item)
        values[item] = fmaf(-vectors[item], dot, values[item]);
    }}
    #pragma unroll
    for (int item = 0; item < 4; ++item)
      q[base + (lane + 32 * item) * N + eigen] = values[item];
  }}
}}
'''


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def direct_replay(vectors, saved):
    kernel().launch(
        (vectors.shape[0], 1, 1), (256, 1, 1),
        (vectors, saved, vectors.shape[0]),
    )
    return vectors


@torch.no_grad()
def leaf(data, steps):
    saved, diagonal, off_diagonal, timers = reduce(data)
    vectors, values = solve(diagonal, off_diagonal, timers, steps)
    return direct_replay(vectors, saved), values


ORIGINAL = sub._e196_lapack_n128_leaf_eigh


@contextmanager
def patched(steps):
    sub._e196_lapack_n128_leaf_eigh = lambda data: leaf(data, steps)
    try:
        yield
    finally:
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL


def parent(data, steps=None):
    if steps is None:
        return sub.custom_kernel(data)
    with patched(steps):
        return sub.custom_kernel(data)


def timed(function, repeats=11):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    matrix = generate_input(
        640, 512, 0, benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    captured = {}
    def capture(data):
        if "leaves" not in captured or data.shape[0] > captured["leaves"].shape[0]:
            captured["leaves"] = data
        return ORIGINAL(data)
    sub._e196_lapack_n128_leaf_eigh = capture
    try:
        sub.custom_kernel(matrix)
    finally:
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL
    leaves = captured["leaves"]
    saved, diagonal, off_diagonal, timers = reduce(leaves)
    vectors, values = solve(diagonal, off_diagonal, timers, 18)
    reference_vectors = vectors.clone()
    candidate_vectors = vectors.clone()
    reference = sub._tensor_wy_backtransform_saved_(reference_vectors, saved)
    candidate = direct_replay(candidate_vectors, saved)
    print(
        f"replay_difference={(reference-candidate).abs().amax().item():.8g} "
        f"leaf_check={check_implementation(leaves, (candidate, values))}",
        flush=True,
    )
    for name, function in (
        ("compact_wy", lambda: sub._tensor_wy_backtransform_saved_(vectors.clone(), saved)),
        ("direct_register", lambda: direct_replay(vectors.clone(), saved)),
    ):
        median, samples = timed(function)
        print(f"replay {name} median={median:.6f} samples={samples}", flush=True)

    variants = [("production", None), ("direct18", 18), ("direct15", 15)]
    for _, steps in variants:
        parent(matrix, steps)
    samples = {name: [] for name, _ in variants}
    for repeat in range(14):
        order = variants if repeat % 2 == 0 else reversed(variants)
        for name, steps in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            output = parent(matrix, steps)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    baseline = statistics.median(samples["production"])
    for name, steps in variants:
        output = parent(matrix, steps)
        median = statistics.median(samples[name])
        print(
            f"parent {name} median={median:.6f} speedup={baseline/median:.6f} "
            f"samples={samples[name]} check={check_implementation(matrix, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
