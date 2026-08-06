"""Persistent CUDA prototype for the E243 n=512 sparse-WY replay.

This experiment deliberately leaves the production factor builder unchanged.
The candidate changes only the replay: one CTA owns a matrix x 32-column tile,
loads all 512 rows of that Q tile once, applies all 16 sparse-WY windows while
the tile remains in shared memory, and stores it once at the end.

Run on GPU 0, for example::

    CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. .venv/bin/python \
      research/e400_sparse_wy_cuda.py --mode all \
      --json-out results/e400_sparse_wy_cuda.json
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import lru_cache
import json
import math
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


KERNEL_NAME = "e400_band32_sparse_wy_persistent_c32_x3"


CUDA_SOURCE = r'''
#include <cuda_runtime.h>
#include <mma.h>
using namespace nvcuda;

constexpr int N = 512;
constexpr int RANK = 32;
constexpr int SUPPORT = 64;
constexpr int COLS = 32;
constexpr int COL_TILES = COLS / 16;
constexpr int TILES = N / COLS;
constexpr int BLOCKS = 16;

// Shared-memory layout (all row major):
//   q      [512,32]  persistent matrix-column tile
//   stage  [ 64,32]  the current sparse union of Q rows
//   v      [ 64,32]  current sparse reflector panel
//   t,p,z  [ 32,32]
// Total: 23,552 floats = 94,208 bytes.
extern "C" __global__ __launch_bounds__(256, 2)
void e400_band32_sparse_wy_persistent_c32_x3(
    float* __restrict__ q_global,
    const float* __restrict__ reflectors,
    const float* __restrict__ factors) {
  const int matrix = blockIdx.x / TILES;
  const int column_tile = blockIdx.x - matrix * TILES;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int column0 = column_tile * COLS;
  const long long qb = (long long)matrix * N * N;
  const long long rb = (long long)matrix * N * BLOCKS * SUPPORT;

  extern __shared__ __align__(128) float storage[];
  float* q = storage;
  float* stage = q + N * COLS;
  float* v = stage + SUPPORT * COLS;
  float* t = v + SUPPORT * RANK;
  float* p = t + RANK * RANK;
  float* z = p + RANK * COLS;

  for (int index = tid; index < N * COLS; index += blockDim.x) {
    const int row = index / COLS;
    const int column = index - row * COLS;
    q[index] = q_global[qb + (long long)row * N + column0 + column];
  }
  __syncthreads();

  #pragma unroll 1
  for (int window = 0; window < 16; ++window) {
    const int high_column = 509 - window * 32;
    const int low_column = max(0, high_column - 31);
    const int block_limit = (N - low_column - 2 + 31) / 32;

    #pragma unroll 1
    for (int spatial = 0; spatial < block_limit; ++spatial) {
      const int union_start = high_column - 30 + spatial * 32;

      for (int index = tid; index < SUPPORT * RANK; index += blockDim.x) {
        const int local_row = index >> 5;
        const int rank = index & 31;
        const int column = high_column - rank;
        const int block_count = column >= 0
            ? (N - column - 2 + 31) / 32 : 0;
        const bool active = column >= 0 && spatial < block_count;
        const int reflector_lane = local_row - (31 - rank);
        const int support = column + 1 + spatial * 32;
        float value = 0.0f;
        if (active && reflector_lane >= 0 && reflector_lane < 32 &&
            support + reflector_lane < N) {
          value = reflectors[
              rb + ((long long)column * BLOCKS + spatial) * SUPPORT
              + reflector_lane];
        }
        v[index] = value;
      }
      for (int index = tid; index < RANK * RANK; index += blockDim.x) {
        const long long factor_base =
            (((long long)matrix * 16 + window) * 16 + spatial)
            * RANK * RANK;
        t[index] = factors[factor_base + index];
      }
      for (int index = tid; index < SUPPORT * COLS; index += blockDim.x) {
        const int local_row = index / COLS;
        const int column = index - local_row * COLS;
        const int row = union_start + local_row;
        stage[index] = row >= 0 && row < N
            ? q[row * COLS + column] : 0.0f;
      }
      __syncthreads();

      // P = V^T Q. Four warps own the 2x2 output tiles.  Every multiply
      // retains the production kernel's three-product TF32 approximation.
      if (warp < 2 * COL_TILES) {
        const int tile_row = warp / COL_TILES;
        const int tile_col = warp - tile_row * COL_TILES;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < SUPPORT; k0 += 8) {
          wmma::fragment<wmma::matrix_a, 16, 16, 8,
                         wmma::precision::tf32, wmma::col_major> ah, al;
          wmma::fragment<wmma::matrix_b, 16, 16, 8,
                         wmma::precision::tf32, wmma::row_major> bh, bl;
          wmma::load_matrix_sync(ah, v + k0 * RANK + tile_row * 16, RANK);
          wmma::load_matrix_sync(bh, stage + k0 * COLS + tile_col * 16, COLS);
          #pragma unroll
          for (int item = 0; item < ah.num_elements; ++item) {
            const float value = ah.x[item];
            const float high = wmma::__float_to_tf32(value);
            ah.x[item] = high;
            al.x[item] = wmma::__float_to_tf32(value - high);
          }
          #pragma unroll
          for (int item = 0; item < bh.num_elements; ++item) {
            const float value = bh.x[item];
            const float high = wmma::__float_to_tf32(value);
            bh.x[item] = high;
            bl.x[item] = wmma::__float_to_tf32(value - high);
          }
          wmma::mma_sync(acc, ah, bh, acc);
          wmma::mma_sync(acc, al, bh, acc);
          wmma::mma_sync(acc, ah, bl, acc);
        }
        wmma::store_matrix_sync(
            p + tile_row * 16 * COLS + tile_col * 16,
            acc, COLS, wmma::mem_row_major);
      }
      __syncthreads();

      // Z = T^T P.
      if (warp < 2 * COL_TILES) {
        const int tile_row = warp / COL_TILES;
        const int tile_col = warp - tile_row * COL_TILES;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < RANK; k0 += 8) {
          wmma::fragment<wmma::matrix_a, 16, 16, 8,
                         wmma::precision::tf32, wmma::col_major> ah, al;
          wmma::fragment<wmma::matrix_b, 16, 16, 8,
                         wmma::precision::tf32, wmma::row_major> bh, bl;
          wmma::load_matrix_sync(ah, t + k0 * RANK + tile_row * 16, RANK);
          wmma::load_matrix_sync(bh, p + k0 * COLS + tile_col * 16, COLS);
          #pragma unroll
          for (int item = 0; item < ah.num_elements; ++item) {
            const float value = ah.x[item];
            const float high = wmma::__float_to_tf32(value);
            ah.x[item] = high;
            al.x[item] = wmma::__float_to_tf32(value - high);
          }
          #pragma unroll
          for (int item = 0; item < bh.num_elements; ++item) {
            const float value = bh.x[item];
            const float high = wmma::__float_to_tf32(value);
            bh.x[item] = high;
            bl.x[item] = wmma::__float_to_tf32(value - high);
          }
          wmma::mma_sync(acc, ah, bh, acc);
          wmma::mma_sync(acc, al, bh, acc);
          wmma::mma_sync(acc, ah, bl, acc);
        }
        wmma::store_matrix_sync(
            z + tile_row * 16 * COLS + tile_col * 16,
            acc, COLS, wmma::mem_row_major);
      }
      __syncthreads();

      // Q <- Q - V Z. Eight warps own the 4x2 output tiles and use Q as
      // the initial accumulator, avoiding another shared-memory update tile.
      {
        const int tile_row = warp / COL_TILES;
        const int tile_col = warp - tile_row * COL_TILES;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
        wmma::load_matrix_sync(
            acc, stage + tile_row * 16 * COLS + tile_col * 16,
            COLS, wmma::mem_row_major);
        #pragma unroll
        for (int k0 = 0; k0 < RANK; k0 += 8) {
          wmma::fragment<wmma::matrix_a, 16, 16, 8,
                         wmma::precision::tf32, wmma::row_major> ah, al;
          wmma::fragment<wmma::matrix_b, 16, 16, 8,
                         wmma::precision::tf32, wmma::row_major> bh, bl;
          wmma::load_matrix_sync(
              ah, v + tile_row * 16 * RANK + k0, RANK);
          wmma::load_matrix_sync(bh, z + k0 * COLS + tile_col * 16, COLS);
          #pragma unroll
          for (int item = 0; item < ah.num_elements; ++item) {
            const float value = ah.x[item];
            const float high = wmma::__float_to_tf32(value);
            ah.x[item] = -high;
            al.x[item] = -wmma::__float_to_tf32(value - high);
          }
          #pragma unroll
          for (int item = 0; item < bh.num_elements; ++item) {
            const float value = bh.x[item];
            const float high = wmma::__float_to_tf32(value);
            bh.x[item] = high;
            bl.x[item] = wmma::__float_to_tf32(value - high);
          }
          wmma::mma_sync(acc, ah, bh, acc);
          wmma::mma_sync(acc, al, bh, acc);
          wmma::mma_sync(acc, ah, bl, acc);
        }
        wmma::store_matrix_sync(
            stage + tile_row * 16 * COLS + tile_col * 16,
            acc, COLS, wmma::mem_row_major);
      }
      __syncthreads();

      for (int index = tid; index < SUPPORT * COLS; index += blockDim.x) {
        const int local_row = index / COLS;
        const int column = index - local_row * COLS;
        const int row = union_start + local_row;
        if (row >= 0 && row < N)
          q[row * COLS + column] = stage[index];
      }
      __syncthreads();
    }
  }

  for (int index = tid; index < N * COLS; index += blockDim.x) {
    const int row = index / COLS;
    const int column = index - row * COLS;
    q_global[qb + (long long)row * N + column0 + column] = q[index];
  }
}
'''


def shared_bytes(columns: int) -> int:
    # q + stage + v + t + p + z
    return (
        512 * columns
        + 64 * columns
        + 64 * 32
        + 32 * 32
        + 2 * 32 * columns
    ) * 4


SHARED_BYTES = shared_bytes(32)


@lru_cache(maxsize=4)
def persistent_kernel(columns: int = 32, tf32x3: bool = True):
    if columns not in (32, 64):
        raise ValueError(columns)
    name = KERNEL_NAME.replace("c32", f"c{columns}")
    if not tf32x3:
        name = name.replace("_x3", "_x1")
    source = CUDA_SOURCE.replace(KERNEL_NAME, name)
    if columns == 64:
        source = source.replace(
            "constexpr int COLS = 32;", "constexpr int COLS = 64;"
        ).replace(
            "__launch_bounds__(256, 2)", "__launch_bounds__(512, 1)"
        )
    if not tf32x3:
        source = source.replace(
            "          wmma::mma_sync(acc, al, bh, acc);\n"
            "          wmma::mma_sync(acc, ah, bl, acc);\n",
            "",
        )
    image = sub._fast_nvrtc_compile(source, name)
    return sub.CUDAKernel(image, name)


@torch.no_grad()
def cuda_replay(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    *,
    columns: int = 32,
    tf32x3: bool = True,
) -> torch.Tensor:
    """Production factor build followed by the persistent CUDA replay."""
    batch = vectors.shape[0]
    factors = torch.empty(
        (batch, 16, 16, 32, 32),
        device=vectors.device,
        dtype=torch.float32,
    )
    sub._e243_build_band32_sparse_wy_kernel[(batch, 16, 16)](
        reflectors,
        factors,
        num_warps=4,
        num_stages=1,
    )
    output = vectors.clone()
    persistent_kernel(columns, tf32x3).launch(
        (batch * (512 // columns), 1, 1),
        (columns * 8, 1, 1),
        (output, reflectors, factors),
        shared_mem=shared_bytes(columns),
    )
    return output


@contextmanager
def patched_replay(
    candidate: bool, columns: int = 64, tf32x3: bool = False
):
    original = sub._e243_band32_sparse_wy_replay
    if candidate:
        sub._e243_band32_sparse_wy_replay = (
            lambda vectors, reflectors: cuda_replay(
                vectors, reflectors, columns=columns, tf32x3=tf32x3
            )
        )
    try:
        yield
    finally:
        sub._e243_band32_sparse_wy_replay = original


def timed(function, repeats: int, warmup: int = 3) -> dict:
    for _ in range(warmup):
        result = function()
        del result
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del result
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def make_mixed_band_replay_input():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    masks = sub.mixed_profile_masks(data)
    band = data[masks["band"]].contiguous()
    tridiagonal, reflectors = sub._e214_band32_to_tridiagonal_n512(band)
    count = band.shape[0]
    vectors = torch.empty_like(band)
    values = torch.empty((count, 512), device=band.device)
    workspace = torch.empty_like(band)
    sub._e187_mixed_tridiag24_kernel().launch(
        (count, 1, 1),
        (512, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    return band, vectors, values, reflectors


@torch.no_grad()
def isolated_experiment(repeats: int) -> dict:
    band, vectors, values, reflectors = make_mixed_band_replay_input()
    production = sub._e243_band32_sparse_wy_replay(vectors, reflectors)
    variants = {
        "c32_x3": cuda_replay(
            vectors, reflectors, columns=32, tf32x3=True
        ),
        "c64_x3": cuda_replay(
            vectors, reflectors, columns=64, tf32x3=True
        ),
        "c32_x1": cuda_replay(
            vectors, reflectors, columns=32, tf32x3=False
        ),
        "c64_x1": cuda_replay(
            vectors, reflectors, columns=64, tf32x3=False
        ),
    }
    torch.cuda.synchronize()
    production_timing = timed(
        lambda: sub._e243_band32_sparse_wy_replay(vectors, reflectors),
        repeats,
    )
    variant_rows = {}
    for name, output in variants.items():
        columns = 32 if "c32" in name else 64
        tf32x3 = "x3" in name
        difference = (output - production).abs()
        check_good, check_message = check_implementation(
            band, (output, values)
        )
        variant_timing = timed(
            lambda columns=columns, tf32x3=tf32x3: cuda_replay(
                vectors,
                reflectors,
                columns=columns,
                tf32x3=tf32x3,
            ),
            repeats,
        )
        variant_rows[name] = {
            "max_abs_difference": float(difference.amax()),
            "mean_abs_difference": float(difference.mean()),
            "check": bool(check_good),
            "check_message": check_message,
            "timing": variant_timing,
            "speedup": production_timing["median_ms"]
            / variant_timing["median_ms"],
        }
    row = {
        "batch": int(vectors.shape[0]),
        "production": production_timing,
        "variants": variant_rows,
    }
    print("isolated", json.dumps(row), flush=True)
    return row


@torch.no_grad()
def parent_experiment(
    *, batch: int, n: int, cond: int, seed: int, profile: str,
    repeats: int,
) -> dict:
    data = generate_input(
        batch, n, cond, benchmark_input_seed(seed), profile
    )
    rows = {}
    for label, candidate, tf32x3 in (
        ("production", False, True),
        ("cuda_c64_x3", True, True),
        ("cuda_c64_x1", True, False),
    ):
        with patched_replay(candidate, columns=64, tf32x3=tf32x3):
            timing = timed(lambda: sub.custom_kernel(data), repeats)
            output = sub.custom_kernel(data)
            torch.cuda.synchronize()
        good, message = check_implementation(data, output)
        rows[label] = {
            **timing,
            "check": bool(good),
            "check_message": message,
        }
        print(
            f"parent={profile}{n} variant={label} "
            f"median_ms={timing['median_ms']:.6f} check={good} {message}",
            flush=True,
        )
    for label in ("cuda_c64_x3", "cuda_c64_x1"):
        rows[label]["speedup"] = (
            rows["production"]["median_ms"] / rows[label]["median_ms"]
        )
    rows["case"] = {
        "batch": batch,
        "n": n,
        "cond": cond,
        "declared_seed": seed,
        "effective_seed": benchmark_input_seed(seed),
        "profile": profile,
    }
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=("compile", "isolated", "mixed512", "dense2048", "all"),
        default="all",
    )
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    if torch.cuda.device_count() != 1:
        print(
            "warning: expected CUDA_VISIBLE_DEVICES=0 (one visible GPU), got "
            f"{torch.cuda.device_count()} visible devices",
            flush=True,
        )
    torch.cuda.set_device(0)
    started = time.time()
    for columns in (32, 64):
        for tf32x3 in (True, False):
            persistent_kernel(columns, tf32x3)
    result = {
        "kernel": KERNEL_NAME,
        "shared_bytes_c32": shared_bytes(32),
        "shared_bytes_c64": shared_bytes(64),
        "device": torch.cuda.get_device_name(0),
        "mode": args.mode,
    }
    if args.mode in ("isolated", "all"):
        result["isolated_mixed_band"] = isolated_experiment(args.repeats)
    if args.mode in ("mixed512", "all"):
        result["mixed512_parent"] = parent_experiment(
            batch=640,
            n=512,
            cond=2,
            seed=770001,
            profile="mixed",
            repeats=args.repeats,
        )
    if args.mode in ("dense2048", "all"):
        result["dense2048_parent"] = parent_experiment(
            batch=8,
            n=2048,
            cond=1,
            seed=224466,
            profile="dense",
            repeats=max(5, args.repeats // 2),
        )
    result["wall_seconds"] = time.time() - started
    print("summary", json.dumps(result), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
