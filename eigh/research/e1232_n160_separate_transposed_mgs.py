"""E1232: split n160 inverse iteration and transposed-shared MGS.

E1231 established that MGS is required and costs about 0.18 ms at the parent.
This candidate runs inverse iteration with E1231's low-shared solver, then one
CTA per matrix transposes Q into shared memory so each repair warp reads rows
contiguously.  The two half-ranges and final cross-half pair preserve the
production repair order.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired
from research import e1230_n160_recompute_left_residency as storage
from research import e1231_n160_mgs_ablation as raw


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = raw.EXPECTED
OUTPUT = ROOT / "results/e1232_n160_separate_transposed_mgs.json"
NAME = "e1232_n160_transposed_shared_adjacent_mgs"
MGS_SHARED = (160 * 160 + 1) * 4
ORIGINAL_LEAF = sub._e107_eigh160
ORIGINAL_IMPL = sub._e083_dense512_impl
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


SOURCE = r'''
#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(256, 2)
void e1232_n160_transposed_shared_adjacent_mgs(
    float* __restrict__ vectors,
    const float* __restrict__ values,
    int batch_count) {
  constexpr int N = 160;
  constexpr int HALF = 80;
  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix >= batch_count) return;
  float* matrix_q = vectors + (long long)matrix * N * N;
  const float* matrix_l = values + (long long)matrix * N;
  extern __shared__ float storage[];
  float* qt = storage;
  float* boundary_dot = qt + N * N;

  // Global accesses are row-major and coalesced; shared accesses below are
  // eigenvector-major so a warp traversing rows is conflict-free.
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    qt[column * N + row] = matrix_q[index];
  }
  __syncthreads();

  #pragma unroll
  for (int parity = 0; parity < 2; ++parity) {
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      for (int local_eigen = 1 + parity + 2 * warp;
           local_eigen < HALF; local_eigen += 16) {
        const int eigen = half * HALF + local_eigen;
        const float gap = matrix_l[eigen] - matrix_l[eigen - 1];
        if (gap < 5.0e-3f) {
          float dot = 0.0f;
          for (int row = lane; row < N; row += 32)
            dot += qt[(eigen - 1) * N + row] * qt[eigen * N + row];
          #pragma unroll
          for (int offset = 16; offset > 0; offset >>= 1)
            dot += __shfl_down_sync(0xffffffff, dot, offset);
          dot = __shfl_sync(0xffffffff, dot, 0);
          const float inverse_norm = rsqrtf(
              fmaxf(1.0f - dot * dot, 1.0e-12f));
          for (int row = lane; row < N; row += 32)
            qt[eigen * N + row] =
                (qt[eigen * N + row] - dot * qt[(eigen - 1) * N + row])
                * inverse_norm;
        }
      }
    }
    __syncthreads();
  }

  // Production computes the only cross-rank pair serially on rank 0, then
  // rank 1 updates the column in parallel.  Preserve that arithmetic order.
  const float boundary_gap = matrix_l[HALF] - matrix_l[HALF - 1];
  if (boundary_gap < 5.0e-3f) {
    if (tid == 0) {
      float dot = 0.0f;
      for (int row = 0; row < N; ++row)
        dot += qt[(HALF - 1) * N + row] * qt[HALF * N + row];
      boundary_dot[0] = dot;
    }
    __syncthreads();
    const float dot = boundary_dot[0];
    const float inverse_norm = rsqrtf(
        fmaxf(1.0f - dot * dot, 1.0e-12f));
    for (int row = tid; row < N; row += blockDim.x)
      qt[HALF * N + row] =
          (qt[HALF * N + row] - dot * qt[(HALF - 1) * N + row])
          * inverse_norm;
    __syncthreads();
  }

  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    matrix_q[index] = qt[column * N + row];
  }
}
'''


@lru_cache(maxsize=1)
def mgs_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def leaf(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    sub._e1008_reduce160_block2_kernel().launch(
        (batch, 1, 1), (320, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E1008_REDUCE160_BLOCK2_SHARED,
    )
    raw.kernel().launch_pdl(
        (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=storage.SHARED_BYTES,
    )
    mgs_kernel().launch(
        (batch, 1, 1), (256, 1, 1), (vectors, values, batch),
        shared_mem=MGS_SHARED,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


def matrix(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def capture(data):
    holder = []

    def wrapped(value):
        holder.append(value.detach().clone())
        return ORIGINAL_LEAF(value)

    sub._e107_eigh160 = wrapped
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e107_eigh160 = ORIGINAL_LEAF
    if len(holder) != 1:
        raise RuntimeError(len(holder))
    return holder[0]


@torch.no_grad()
def run(data, enabled, audit=False):
    calls = {"safe_impl_rows": 0}

    def impl(value, *, safe_split):
        if safe_split:
            calls["safe_impl_rows"] += int(value.shape[0])
        return ORIGINAL_IMPL(value, safe_split=safe_split)

    sub._e107_eigh160 = leaf if enabled else ORIGINAL_LEAF
    if audit:
        sub._e083_dense512_impl = impl
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._e107_eigh160 = ORIGINAL_LEAF
        sub._e083_dense512_impl = ORIGINAL_IMPL
    return output, calls


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    leaves = capture(data)
    old = ORIGINAL_LEAF(leaves)
    new = leaf(leaves)
    differences = {
        "q_max_abs": float((old[0] - new[0]).abs().amax()),
        "l_max_abs": float((old[1] - new[1]).abs().amax()),
    }
    stage = paired(lambda: ORIGINAL_LEAF(leaves), lambda: leaf(leaves), 32)
    output, calls = run(data, True, True)
    checker = list(check_implementation(data, output))
    del output
    parent = None
    rotations = []
    decision = "NO_GO_STAGE"
    if checker[0] and calls["safe_impl_rows"] == 0 and stage["paired_saving_median_ms"] > 0:
        parent = paired(lambda: run(data, False)[0], lambda: run(data, True)[0], 32)
        decision = "NO_GO_PARENT"
        if parent["paired_saving_median_ms"] >= 0.08:
            decision = "PROMOTE_TO_ROTATIONS"
            for rotation in ROTATIONS:
                local = matrix(rotation)
                result, local_calls = run(local, True, True)
                check = list(check_implementation(local, result))
                rotations.append({"rotation": rotation, "checker": check, "calls": local_calls})
                if not check[0] or local_calls["safe_impl_rows"]:
                    decision = "NO_GO_ROTATION"
                    break
    result = {
        "experiment": "E1232 n160 separate transposed-shared MGS",
        "submission_sha256": EXPECTED,
        "mgs_shared_bytes": MGS_SHARED,
        "differences": differences,
        "stage_timing": stage,
        "checker": checker,
        "calls": calls,
        "parent_timing": parent,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
