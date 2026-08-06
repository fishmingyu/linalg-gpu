"""E694: persistent cluster8 WMMA Chebyshev recurrence for repeated512."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "4dc2a908b7d55e96a233c72fc714db4acdf4db8cbe240698d4860319f691cae7"
ORIGINAL = sub.mixed_repeated_krylov_eigh

NAME = "e694_repeated512_cluster8_chebyshev15"
SOURCE = r'''
#include <cuda_runtime.h>
#include <mma.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;
namespace wmma = nvcuda::wmma;

constexpr int N = 512;
constexpr int WIDTH = 40;
constexpr int STEPS = 16;
constexpr int CLUSTER = 8;
constexpr int ROWS_PER_CTA = 64;
constexpr int WARPS = 12;
constexpr int A_TILE = 16 * 8;
constexpr int B_TILE = 8 * 16;
constexpr int C_TILE = 16 * 16;

extern "C" __global__ __cluster_dims__(8, 1, 1)
__launch_bounds__(384, 1)
void e694_repeated512_cluster8_chebyshev15(
    const float* __restrict__ matrix,
    float* __restrict__ powers,
    int batch_count) {
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix_id = blockIdx.x / CLUSTER;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix_id >= batch_count) return;

  __shared__ float a_stage[WARPS * A_TILE];
  __shared__ float b_stage[WARPS * B_TILE];
  __shared__ float c_stage[WARPS * C_TILE];
  float* local_a = a_stage + warp * A_TILE;
  float* local_b = b_stage + warp * B_TILE;
  float* local_c = c_stage + warp * C_TILE;

  const int tile_m = warp / 3;
  const int tile_n = warp - tile_m * 3;
  const int output_row = rank * ROWS_PER_CTA + tile_m * 16;
  const int output_column = tile_n * 16;
  const long long matrix_base = (long long)matrix_id * N * N;

  for (int step = 1; step < STEPS; ++step) {
    wmma::fragment<wmma::accumulator, 16, 16, 8, float> accumulator;
    wmma::fill_fragment(accumulator, 0.0f);
    const float scale = step == 1 ? 1.0f : 2.0f;
    #pragma unroll 1
    for (int k_base = 0; k_base < N; k_base += 8) {
      for (int index = lane; index < A_TILE; index += 32) {
        const int row = index / 8;
        const int k = index - row * 8;
        const float value = scale * matrix[
            matrix_base + (long long)(output_row + row) * N + k_base + k];
        local_a[index] = wmma::__float_to_tf32(value);
      }
      for (int index = lane; index < B_TILE; index += 32) {
        const int k = index / 16;
        const int column = index - k * 16;
        const int global_column = output_column + column;
        const float value = global_column < WIDTH
            ? powers[(((long long)matrix_id * STEPS + step - 1) * N
                       + k_base + k) * WIDTH + global_column]
            : 0.0f;
        local_b[index] = wmma::__float_to_tf32(value);
      }
      __syncwarp();
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> a_fragment;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> b_fragment;
      wmma::load_matrix_sync(a_fragment, local_a, 8);
      wmma::load_matrix_sync(b_fragment, local_b, 16);
      wmma::mma_sync(accumulator, a_fragment, b_fragment, accumulator);
      __syncwarp();
    }

    if (step >= 2) {
      for (int index = lane; index < C_TILE; index += 32) {
        const int row = index / 16;
        const int column = index - row * 16;
        const int global_column = output_column + column;
        local_c[index] = global_column < WIDTH
            ? powers[(((long long)matrix_id * STEPS + step - 2) * N
                       + output_row + row) * WIDTH + global_column]
            : 0.0f;
      }
      __syncwarp();
      wmma::fragment<wmma::accumulator, 16, 16, 8, float> old;
      wmma::load_matrix_sync(old, local_c, 16, wmma::mem_row_major);
      #pragma unroll
      for (int item = 0; item < accumulator.num_elements; ++item)
        accumulator.x[item] -= old.x[item];
    }
    wmma::store_matrix_sync(
        local_c, accumulator, 16, wmma::mem_row_major);
    __syncwarp();
    for (int index = lane; index < C_TILE; index += 32) {
      const int row = index / 16;
      const int column = index - row * 16;
      const int global_column = output_column + column;
      if (global_column < WIDTH)
        powers[(((long long)matrix_id * STEPS + step) * N
                + output_row + row) * WIDTH + global_column] = local_c[index];
    }
    __threadfence();
    cluster.sync();
  }
}
'''


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def fused_powers(data, seed):
    batch = data.shape[0]
    powers = torch.empty((batch, 16, 512, 40), device=data.device)
    powers[:, 0].copy_(seed)
    kernel().launch(
        (batch * 8, 1, 1), (384, 1, 1),
        (data, powers, batch),
    )
    return powers


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def mixed_repeated_krylov_eigh(",
        "def e694_repeated_krylov_eigh(", 1,
    )
    old = '''    # Write every Chebyshev power into one strided-batched workspace.  This
    # avoids sixteen separate allocations and the former 53.75-MiB stack copy
    # on the scored mixed batch.
    powers = torch.empty(
        (batch, groups, n, seed_width),
        device=data.device,
        dtype=data.dtype,
    )
    powers[:, 0].copy_(seed)
    torch.bmm(data, powers[:, 0], out=powers[:, 1])
    for index in range(2, groups):
        torch.baddbmm(
            powers[:, index - 2],
            data,
            powers[:, index - 1],
            beta=-1.0,
            alpha=2.0,
            out=powers[:, index],
        )
'''
    new = '''    if n == 512 and seed_width == 40:
        powers = _e694_fused_powers(data, seed)
    else:
        powers = torch.empty(
            (batch, groups, n, seed_width), device=data.device, dtype=data.dtype
        )
        powers[:, 0].copy_(seed)
        torch.bmm(data, powers[:, 0], out=powers[:, 1])
        for index in range(2, groups):
            torch.baddbmm(
                powers[:, index - 2], data, powers[:, index - 1],
                beta=-1.0, alpha=2.0, out=powers[:, index]
            )
'''
    if source.count(old) != 1: raise RuntimeError("recurrence anchor changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__); namespace["_e694_fused_powers"] = fused_powers
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e694_repeated_krylov_eigh"]


CANDIDATE = build_candidate()


def matrix_for(global_seed=None):
    declared = 770001 if global_seed is None else _combine(770001, global_seed)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


def repeated_group(data):
    mask = sub.mixed_profile_masks(data)["repeated"]
    return data[mask].contiguous(), int(mask.sum())


@contextlib.contextmanager
def variant(candidate):
    sub.mixed_repeated_krylov_eigh = CANDIDATE if candidate else ORIGINAL
    try: yield
    finally: sub.mixed_repeated_krylov_eigh = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate):
    with variant(candidate): return sub.custom_kernel(matrix)


def elapsed(fn):
    clear_l2_cache(); begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output; return value


def paired(old, new, pairs):
    old(); new(); new(); old(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1: order = tuple(reversed(order))
        row = {name: elapsed(fn) for name, fn in order}
        a.append(row["old"]); b.append(row["new"]); savings.append(row["old"] - row["new"])
    return {"old_ms": statistics.median(a), "new_ms": statistics.median(b),
            "saving_ms": statistics.median(savings), "wins": sum(x > 0 for x in savings),
            "pairs": pairs, "old_samples": a, "new_samples": b, "savings": savings}


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH: raise RuntimeError(source_hash())
    actual = matrix_for(); repeated, count = repeated_group(actual)
    candidate = CANDIDATE(repeated)
    stage_check = check_implementation(repeated, candidate)
    parent_check = check_implementation(actual, parent(actual, True))
    print("actual", count, stage_check, parent_check, flush=True)
    stage = paired(lambda: ORIGINAL(repeated), lambda: CANDIDATE(repeated), 24)
    print("stage", stage, flush=True)
    checks = []
    if stage_check[0] and parent_check[0] and stage["saving_ms"] > 0.2:
        for seed in (17, 5907, 99173, 20260703):
            local = matrix_for(seed); group, local_count = repeated_group(local)
            stage_output = CANDIDATE(group); parent_output = parent(local, True)
            row = {"seed": seed, "count": local_count,
                   "stage": check_implementation(group, stage_output),
                   "parent": check_implementation(local, parent_output)}
            checks.append(row); print("check", row, flush=True)
            if not row["stage"][0] or not row["parent"][0]: break
    parent32 = None
    if len(checks) == 4 and all(r["stage"][0] and r["parent"][0] for r in checks):
        parent32 = paired(lambda: parent(actual, False), lambda: parent(actual, True), 32)
        print("parent", parent32, flush=True)
    result = {"experiment": "E694 persistent cluster8 repeated512 Chebyshev",
              "source_hash": EXPECTED_HASH, "count": count,
              "actual_stage": stage_check, "actual_parent": parent_check,
              "stage24": stage, "checks": checks, "parent32": parent32,
              "decision": "GO" if parent32 and parent32["saving_ms"] >= 0.4
              and parent32["wins"] >= 24 else "NO_GO", "source_hash_after": source_hash()}
    (ROOT / "results/e694_repeated_cluster8_chebyshev.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
