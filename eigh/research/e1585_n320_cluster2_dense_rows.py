"""E1585: genuinely distributed cluster-2 n320 Householder reducer.

Each cluster rank owns 160 complete rows of the symmetric active matrix.  The
two ranks cooperate on Householder norms, exchange the two vector halves via
DSM, and use warp-per-row matvecs.  This is a research prototype only: it
patches the current pooled mixed512 n320 leaf without modifying submission.py.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1585_n320_cluster2_dense_rows.json"
NAME = "e1585_reduce320_cluster2_dense_rows"
ORIGINAL = sub.owned_eigh_n320
N = 320
ROWS = 160
B = 4
SHARED_FLOATS = ROWS * N + 2 * B * N + N + 64 + 2 * B
SHARED_BYTES = SHARED_FLOATS * 4


SOURCE = r'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int N = 320;
constexpr int ROWS = 160;
constexpr int B = 4;

__device__ __forceinline__ float warp_sum(float value) {
  #pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffffu, value, offset);
  return value;
}

__device__ __forceinline__ float cta_sum(float value, float* scratch) {
  const int tid = threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  value = warp_sum(value);
  if (lane == 0) scratch[warp] = value;
  __syncthreads();
  if (warp == 0) {
    float total = lane < 16 ? scratch[lane] : 0.0f;
    total = warp_sum(total);
    if (lane == 0) scratch[0] = total;
  }
  __syncthreads();
  return scratch[0];
}

__device__ __forceinline__ float cluster_sum(
    float value, float* scratch, cg::cluster_group cluster) {
  const int tid = threadIdx.x;
  const int rank = cluster.block_rank();
  const float local = cta_sum(value, scratch);
  cluster.sync();
  float* root = cluster.map_shared_rank(scratch, 0);
  if (rank == 0 && tid == 0) {
    float* other = cluster.map_shared_rank(scratch, 1);
    scratch[63] = local + other[0];
  }
  cluster.sync();
  const float total = root[63];
  cluster.sync();
  return total;
}

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(512, 1)
void e1585_reduce320_cluster2_dense_rows(
    const float* __restrict__ input,
    float* __restrict__ saved,
    float* __restrict__ dout,
    float* __restrict__ eout,
    unsigned long long* __restrict__ timers) {
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix = blockIdx.x >> 1;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int first = rank * ROWS;

  extern __shared__ float sm[];
  float* a = sm;
  float* V = a + ROWS * N;
  float* W = V + B * N;
  float* xvec = W + B * N;
  float* scratch = xvec + N;
  float* coeff_a = scratch + 64;
  float* coeff_b = coeff_a + B;

  const float* src = input + (long long)matrix * N * N;
  float* sv = saved + (long long)matrix * N * N;
  float* out_d = dout + (long long)matrix * N;
  float* out_e = eout + (long long)matrix * N;

  // Lower-triangle authoritative initialization, expanded into 160 complete
  // rows per rank.  Complete rows make A*v local and coalesced thereafter.
  for (int index = tid; index < ROWS * N; index += blockDim.x) {
    const int lr = index / N;
    const int column = index - lr * N;
    const int row = first + lr;
    const int rr = row >= column ? row : column;
    const int cc = row >= column ? column : row;
    a[index] = src[rr * N + cc];
  }
  __syncthreads();
  if (rank == 0 && tid == 0) timers[matrix * 5] = clock64();

  for (int panel = 0; panel < N - 2; panel += B) {
    const int count = min(B, N - 2 - panel);
    #pragma unroll
    for (int p = 0; p < B; ++p) {
      if (p >= count) break;
      const int column = panel + p;
      const int begin = column + 1;

      float local_norm = 0.0f;
      for (int lr = tid; lr < ROWS; lr += blockDim.x) {
        const int row = first + lr;
        float value = 0.0f;
        if (row >= begin) {
          value = a[lr * N + column];
          #pragma unroll
          for (int h = 0; h < B; ++h)
            if (h < p)
              value -= V[h * N + row] * W[h * N + column]
                     + W[h * N + row] * V[h * N + column];
          xvec[row] = value;
          local_norm = fmaf(value, value, local_norm);
        }
      }
      const float norm2 = cluster_sum(local_norm, scratch, cluster);

      // The rank owning begin publishes the first Householder entry.  Rank 0
      // computes common scalar parameters in its scratch for both CTAs.
      if (tid == 0) scratch[61] = 0.0f;
      __syncthreads();
      if (begin >= first && begin < first + ROWS && tid == 0)
        scratch[61] = xvec[begin];
      cluster.sync();
      if (rank == 0 && tid == 0) {
        const int owner = begin >= ROWS;
        float* owner_scratch = cluster.map_shared_rank(scratch, owner);
        const float first_value = owner_scratch[61];
        const float norm = sqrtf(norm2);
        const float beta = -copysignf(norm, first_value);
        const float rn = sqrtf(fmaxf(
            2.0f * norm * (norm + fabsf(first_value)), 0.0f));
        scratch[60] = beta;
        scratch[62] = rn > 0.0f ? 1.0f / rn : 0.0f;
      }
      cluster.sync();
      float* root_scratch = cluster.map_shared_rank(scratch, 0);
      const float beta = root_scratch[60];
      const float inverse_norm = root_scratch[62];

      if (column >= first && column < first + ROWS && tid == 0) {
        const int lr = column - first;
        float diagonal = a[lr * N + column];
        #pragma unroll
        for (int h = 0; h < B; ++h)
          if (h < p)
            diagonal -= 2.0f * V[h * N + column] * W[h * N + column];
        out_d[column] = diagonal;
        out_e[column] = beta;
      }

      // Form the locally owned half of v and then replicate the remote half
      // through DSM.  Both CTAs subsequently have identical complete V/W.
      for (int lr = tid; lr < ROWS; lr += blockDim.x) {
        const int row = first + lr;
        if (row >= begin) {
          float value = xvec[row];
          if (row == begin) value -= beta;
          value *= inverse_norm;
          V[p * N + row] = value;
          sv[column * N + row] = value;
        } else {
          V[p * N + row] = 0.0f;
        }
      }
      __syncthreads();
      cluster.sync();
      float* remote_V = cluster.map_shared_rank(V, 1 - rank);
      for (int i = tid; i < ROWS; i += blockDim.x) {
        const int remote_row = (1 - rank) * ROWS + i;
        V[p * N + remote_row] = remote_V[p * N + remote_row];
      }
      __syncthreads();

      // Panel correction coefficients are cheap enough to compute redundantly
      // now that every rank owns complete V/W, avoiding extra cluster barriers.
      #pragma unroll
      for (int h = 0; h < B; ++h) {
        if (h < p) {
          float da = 0.0f;
          float db = 0.0f;
          for (int row = begin + tid; row < N; row += blockDim.x) {
            da = fmaf(W[h * N + row], V[p * N + row], da);
            db = fmaf(V[h * N + row], V[p * N + row], db);
          }
          coeff_a[h] = cta_sum(da, scratch);
          coeff_b[h] = cta_sum(db, scratch);
        }
      }

      // Sixteen warps own local rows.  A complete dense row turns the long
      // G=2 shared-memory dot into a coalesced warp reduction.
      for (int lr = warp; lr < ROWS; lr += 16) {
        const int row = first + lr;
        if (row >= begin) {
          float product = 0.0f;
          for (int column2 = begin + lane; column2 < N; column2 += 32)
            product = fmaf(a[lr * N + column2],
                           V[p * N + column2], product);
          product = warp_sum(product);
          if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < B; ++h)
              if (h < p)
                product -= V[h * N + row] * coeff_a[h]
                         + W[h * N + row] * coeff_b[h];
            W[p * N + row] = product;
          }
        }
      }
      __syncthreads();
      cluster.sync();
      float* remote_W = cluster.map_shared_rank(W, 1 - rank);
      for (int i = tid; i < ROWS; i += blockDim.x) {
        const int remote_row = (1 - rank) * ROWS + i;
        W[p * N + remote_row] = remote_W[p * N + remote_row];
      }
      __syncthreads();

      float local_projection = 0.0f;
      for (int row = begin + tid; row < N; row += blockDim.x)
        local_projection = fmaf(
            V[p * N + row], W[p * N + row], local_projection);
      const float projection = cta_sum(local_projection, scratch);
      for (int row = begin + tid; row < N; row += blockDim.x)
        W[p * N + row] = 2.0f * (
            W[p * N + row] - projection * V[p * N + row]);
      __syncthreads();
    }

    const int begin = panel + count;
    // Each rank updates all trailing columns of its 160 rows.  Across the two
    // CTAs this performs the same O(n^2) work as one symmetric update while
    // preserving complete local rows for the next warp-per-row matvec.
    for (int lr = warp; lr < ROWS; lr += 16) {
      const int row = first + lr;
      if (row >= begin) {
        for (int column = begin + lane; column < N; column += 32) {
          float value = a[lr * N + column];
          #pragma unroll
          for (int h = 0; h < B; ++h) {
            if (h < count)
              value -= V[h * N + row] * W[h * N + column]
                     + W[h * N + row] * V[h * N + column];
          }
          a[lr * N + column] = value;
        }
      }
    }
    __syncthreads();
  }

  if (rank == 1 && tid == 0) {
    out_e[N - 2] = a[(N - 1 - first) * N + N - 2];
    out_e[N - 1] = 0.0f;
    out_d[N - 2] = a[(N - 2 - first) * N + N - 2];
    out_d[N - 1] = a[(N - 1 - first) * N + N - 1];
  }
  cluster.sync();
  if (rank == 0 && tid == 0) {
    timers[matrix * 5 + 1] = clock64();
    timers[matrix * 5 + 4] = 1ULL;
  }
}
'''


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def candidate_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def allocate(matrix):
    batch = matrix.shape[0]
    saved = torch.empty_like(matrix)
    diagonal = torch.empty((batch, N), device=matrix.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.zeros((batch, 5), device=matrix.device, dtype=torch.int64)
    return saved, diagonal, off_diagonal, timers


@torch.no_grad()
def launch_candidate_reduce(matrix, outputs=None):
    outputs = allocate(matrix) if outputs is None else outputs
    saved, diagonal, off_diagonal, timers = outputs
    candidate_kernel().launch(
        (matrix.shape[0] * 2, 1, 1),
        (512, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=SHARED_BYTES,
    )
    return outputs


@torch.no_grad()
def launch_production_reduce(matrix, outputs=None):
    outputs = allocate(matrix) if outputs is None else outputs
    saved, diagonal, off_diagonal, timers = outputs
    sub._e147_reduce320_kernel().launch(
        (matrix.shape[0], 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    return outputs


@torch.no_grad()
def candidate_leaf(matrix):
    saved, diagonal, off_diagonal, timers = launch_candidate_reduce(matrix)
    vectors = torch.empty_like(matrix)
    values = torch.empty_like(diagonal)
    # Default-queue ordering already makes the producer complete.  The normal
    # launch deliberately avoids conflating the reducer experiment with PDL.
    sub._e147_solve320_kernel().launch(
        (matrix.shape[0] * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched_candidate():
    sub.owned_eigh_n320 = candidate_leaf
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL


@torch.no_grad()
def matrix_for():
    return generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")


@torch.no_grad()
def capture_leaf(data):
    captured = []

    def wrapper(matrix):
        captured.append(matrix.detach())
        return ORIGINAL(matrix)

    sub.owned_eigh_n320 = wrapper
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one pooled n320 leaf, got {len(captured)}")
    return captured[0]


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(functions, pairs):
    names = tuple(functions)
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in names}
    for index in range(pairs):
        order = names if index % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    medians = {name: statistics.median(row) for name, row in samples.items()}
    return {"medians_ms": medians, "samples_ms": samples}


@torch.no_grad()
def run_parent(data, candidate):
    if candidate:
        with patched_candidate():
            return sub.custom_kernel(data)
    return sub.custom_kernel(data)


def compare_reductions(production, candidate):
    result = {}
    for name, old, new in zip(
        ("saved", "diagonal", "off_diagonal"), production[:3], candidate[:3]
    ):
        if name == "saved":
            rows = torch.arange(N, device=old.device)[None, :, None]
            columns = torch.arange(N, device=old.device)[None, None, :]
            mask = rows < columns
            difference = (old - new).masked_fill(mask, 0.0)
        else:
            difference = old - new
        result[name] = {
            "finite": bool(torch.isfinite(new).all()),
            "max_abs": float(difference.abs().amax()),
            "rms": float(difference.square().mean().sqrt()),
        }
    return result


def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    print({"shared_bytes": SHARED_BYTES, "shared_floats": SHARED_FLOATS}, flush=True)
    data = matrix_for()
    projected = capture_leaf(data)
    print("projected", tuple(projected.shape), flush=True)

    production_outputs = launch_production_reduce(projected)
    candidate_outputs = launch_candidate_reduce(projected)
    torch.cuda.synchronize()
    reduction_comparison = compare_reductions(production_outputs, candidate_outputs)
    print("reduction comparison", reduction_comparison, flush=True)

    reduce_timing = paired(
        {
            "production": lambda: launch_production_reduce(projected),
            "candidate": lambda: launch_candidate_reduce(projected),
        },
        16,
    )
    reduce_saving = (
        reduce_timing["medians_ms"]["production"]
        - reduce_timing["medians_ms"]["candidate"]
    )
    print("reduce timing", reduce_timing["medians_ms"], flush=True)

    production_leaf = ORIGINAL(projected)
    new_leaf = candidate_leaf(projected)
    torch.cuda.synchronize()
    leaf_check = list(check_implementation(projected, new_leaf))
    leaf_finite = bool(torch.isfinite(new_leaf[0]).all() and torch.isfinite(new_leaf[1]).all())
    leaf_delta = {
        "vectors_max_abs": float((production_leaf[0] - new_leaf[0]).abs().amax()),
        "values_max_abs": float((production_leaf[1] - new_leaf[1]).abs().amax()),
    }
    print("leaf", leaf_check, leaf_finite, leaf_delta, flush=True)

    leaf_timing = None
    parent_check = None
    parent_timing = None
    decision = "NO_GO_CORRECTNESS"
    if leaf_check[0] and leaf_finite:
        leaf_timing = paired(
            {"production": lambda: ORIGINAL(projected), "candidate": lambda: candidate_leaf(projected)},
            12,
        )
        parent_output = run_parent(data, True)
        torch.cuda.synchronize()
        parent_check = list(check_implementation(data, parent_output))
        print("parent check", parent_check, flush=True)
        if parent_check[0]:
            parent_timing = paired(
                {
                    "production": lambda: run_parent(data, False),
                    "candidate": lambda: run_parent(data, True),
                },
                16,
            )
            old = parent_timing["samples_ms"]["production"]
            new = parent_timing["samples_ms"]["candidate"]
            savings = [a - b for a, b in zip(old, new)]
            parent_timing["paired_saving_median_ms"] = statistics.median(savings)
            parent_timing["wins"] = sum(value > 0 for value in savings)
            decision = (
                "CONTINUE_ROTATIONS"
                if reduce_saving >= 0.40
                and parent_timing["paired_saving_median_ms"] >= 0.30
                and parent_timing["wins"] >= 11
                else "NO_GO_PARENT_GATE"
            )

    result = {
        "experiment": "E1585 distributed cluster-2 dense-row n320 reducer",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "explicit_streams": False,
        "projected_shape": list(projected.shape),
        "shared_bytes_per_cta": SHARED_BYTES,
        "reduction_comparison": reduction_comparison,
        "reduce_timing": reduce_timing,
        "reduce_saving_ms": reduce_saving,
        "leaf_checker": leaf_check,
        "leaf_finite": leaf_finite,
        "leaf_delta": leaf_delta,
        "leaf_timing": leaf_timing,
        "parent_checker": parent_check,
        "parent_timing": parent_timing,
        "kill_criteria": {
            "reducer_saving_ms": 0.40,
            "parent_saving_ms": 0.30,
            "parent_wins_of_16": 11,
        },
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "reduce_timing": reduce_timing["medians_ms"],
        "reduce_saving_ms": reduce_saving,
        "leaf_checker": leaf_check,
        "leaf_timing": None if leaf_timing is None else leaf_timing["medians_ms"],
        "parent_checker": parent_check,
        "parent_timing": parent_timing,
        "decision": decision,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
