"""Cluster-4 n176 tridiagonal eigensolve prototype."""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


NAME = "research_e225_solve176_cluster4"


def source() -> str:
    text = (
        sub._e107_solve160_source()
        .replace("constexpr int N = 160;", "constexpr int N = 176;")
        .replace("constexpr int HALF = 80;", "constexpr int HALF = 44;")
        .replace(sub._E107_SOLVE160_NAME, NAME)
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int matrix_id = blockIdx.x >> 1;", "const int matrix_id = blockIdx.x >> 2;")
        .replace("__launch_bounds__(384, 4)", "__launch_bounds__(256, 1)")
    )
    if text.count("step < 24") != 1:
        raise RuntimeError("Sturm template changed")
    text = text.replace("step < 24", "step < 23", 1)
    text = sub._parallelize_n176_adjacent_mgs(text)

    begin = text.index("  // Repair the only adjacent pair split across ranks")
    end = text.index(
        "  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();",
        begin,
    )
    boundary = r'''  // Repair the three adjacent pairs split across four ranks.
  for (int boundary = 1; boundary < 4; ++boundary) {
    float* q_left = cluster.map_shared_rank(q, boundary - 1);
    float* q_right = cluster.map_shared_rank(q, boundary);
    const int eigen = boundary * HALF;
    const float gap = output_l[matrix_id * N + eigen] -
        output_l[matrix_id * N + eigen - 1];
    if (gap < 5.0e-3f) {
      if (rank == 0 && tid == 0) {
        float dot = 0.0f;
        for (int row = 0; row < N; ++row)
          dot += q_left[row * HALF + HALF - 1] * q_right[row * HALF];
        partial[0] = dot;
      }
      cluster.sync();
      const float dot = partial0[0];
      const float inverse_norm = rsqrtf(fmaxf(1.0f - dot * dot, 1.0e-12f));
      if (rank == boundary)
        for (int row = tid; row < N; row += blockDim.x)
          q[row * HALF] = (q[row * HALF] -
              dot * q_left[row * HALF + HALF - 1]) * inverse_norm;
      cluster.sync();
    }
  }
'''
    return text[:begin] + boundary + text[end:]


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def solve(data: torch.Tensor):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty((batch, 176), device=data.device)
    reflectors = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    events[0].record()
    sub._e185_reduce176_block4_kernel().launch(
        (batch, 1, 1),
        (768, 1, 1),
        (data, reflectors, diagonal, off_diagonal, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    events[1].record()
    kernel().launch(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (reflectors, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    events[2].record()
    vectors = sub._tensor_wy_backtransform_saved_(vectors, reflectors)
    events[3].record()
    events[3].synchronize()
    return (vectors, values), [
        events[i].elapsed_time(events[i + 1]) for i in range(3)
    ]


@torch.no_grad()
def main():
    data = generate_input(
        40, 176, 1, benchmark_input_seed(423011), "dense"
    )
    output, phases = solve(data)
    print(phases, check_implementation(data, output))
    for _ in range(10):
        output, phases = solve(data)
        print(phases, sum(phases))


if __name__ == "__main__":
    main()
