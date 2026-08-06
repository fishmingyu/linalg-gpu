"""Bounded raw-CUDA A/B for the n512 compact symmetric-update tile.

The dense2048 parent spends about 2.56 ms in its n512 dense-to-band leaf.
This experiment replaces only the Triton 64x64 rank-32 symmetric update with
an NVRTC CUDA/WMMA kernel.  It supports the parent's selected TF32 arithmetic
as well as the three-product TF32 research path,
uses the single default CUDA queue, and never edits ``submission.py``.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAME = "bw440_compact_symmetric_update_n512_wmma_x3"


SOURCE = r'''
#include <cuda_runtime.h>
#include <mma.h>
namespace wmma = nvcuda::wmma;

extern "C" __global__ __launch_bounds__(256, 2)
void bw440_compact_symmetric_update_n512_wmma_x3(
    const float* __restrict__ matrix,
    const float* __restrict__ panel,
    const float* __restrict__ companion,
    float* __restrict__ output,
    int active_start,
    int panel_rows,
    int use_x3) {
  constexpr int N = 512;
  constexpr int RANK = 32;
  constexpr int TILES = 8;
  const int linear = blockIdx.x;
  const int matrix_id = linear / (TILES * TILES);
  const int remainder = linear - matrix_id * TILES * TILES;
  const int tile_row = remainder / TILES;
  const int tile_col = remainder - tile_row * TILES;
  const int warp = threadIdx.x >> 5;
  const long long matrix_base = (long long)matrix_id * N * N;
  const long long panel_base = (long long)matrix_id * panel_rows * RANK;
  const long long companion_base = (long long)matrix_id * N * RANK;

  #pragma unroll
  for (int local_tile = warp; local_tile < 16; local_tile += 8) {
    const int sub_row = local_tile >> 2;
    const int sub_col = local_tile & 3;
    const int row = tile_row * 64 + sub_row * 16;
    const int col = tile_col * 64 + sub_col * 16;

    wmma::fragment<wmma::accumulator, 16, 16, 8, float> acc;
    wmma::load_matrix_sync(
        acc, matrix + matrix_base + (long long)row * N + col,
        N, wmma::mem_row_major);

    #pragma unroll
    for (int k0 = 0; k0 < RANK; k0 += 8) {
      // -V(row,:) * W(col,:)^T.  V is physically column-major.
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::col_major> vah, val;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::col_major> wch, wcl;
      if (row >= active_start) {
        wmma::load_matrix_sync(
            vah, panel + panel_base + (row - active_start) + k0 * panel_rows,
            panel_rows);
      } else {
        #pragma unroll
        for (int item = 0; item < vah.num_elements; ++item) vah.x[item] = 0.0f;
      }
      wmma::load_matrix_sync(
          wch, companion + companion_base + (long long)col * RANK + k0,
          RANK);
      #pragma unroll
      for (int item = 0; item < vah.num_elements; ++item) {
        const float value = vah.x[item];
        const float high = wmma::__float_to_tf32(value);
        vah.x[item] = -high;
        val.x[item] = -wmma::__float_to_tf32(value - high);
      }
      #pragma unroll
      for (int item = 0; item < wch.num_elements; ++item) {
        const float value = wch.x[item];
        const float high = wmma::__float_to_tf32(value);
        wch.x[item] = high;
        wcl.x[item] = wmma::__float_to_tf32(value - high);
      }
      wmma::mma_sync(acc, vah, wch, acc);
      if (use_x3) {
        wmma::mma_sync(acc, val, wch, acc);
        wmma::mma_sync(acc, vah, wcl, acc);
      }

      // -W(row,:) * V(col,:)^T.
      wmma::fragment<wmma::matrix_a, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> wrh, wrl;
      wmma::fragment<wmma::matrix_b, 16, 16, 8,
                     wmma::precision::tf32, wmma::row_major> vch, vcl;
      wmma::load_matrix_sync(
          wrh, companion + companion_base + (long long)row * RANK + k0,
          RANK);
      if (col >= active_start) {
        wmma::load_matrix_sync(
            vch, panel + panel_base + (col - active_start) + k0 * panel_rows,
            panel_rows);
      } else {
        #pragma unroll
        for (int item = 0; item < vch.num_elements; ++item) vch.x[item] = 0.0f;
      }
      #pragma unroll
      for (int item = 0; item < wrh.num_elements; ++item) {
        const float value = wrh.x[item];
        const float high = wmma::__float_to_tf32(value);
        wrh.x[item] = -high;
        wrl.x[item] = -wmma::__float_to_tf32(value - high);
      }
      #pragma unroll
      for (int item = 0; item < vch.num_elements; ++item) {
        const float value = vch.x[item];
        const float high = wmma::__float_to_tf32(value);
        vch.x[item] = high;
        vcl.x[item] = wmma::__float_to_tf32(value - high);
      }
      wmma::mma_sync(acc, wrh, vch, acc);
      if (use_x3) {
        wmma::mma_sync(acc, wrl, vch, acc);
        wmma::mma_sync(acc, wrh, vcl, acc);
      }
    }
    wmma::store_matrix_sync(
        output + matrix_base + (long long)row * N + col,
        acc, N, wmma::mem_row_major);
  }
}
'''


def cuda_kernel():
    image = sub._fast_nvrtc_compile(SOURCE, NAME)
    return sub.CUDAKernel(image, NAME)


class Adapter:
    def __init__(self, kernel):
        self.kernel = kernel

    def __getitem__(self, ignored_grid):
        def launch(
            matrix,
            panel,
            companion,
            output,
            n,
            active_start,
            panel_rows,
            *,
            block,
            use_tf32x3,
            num_warps,
            num_stages,
        ):
            if int(n) != 512 or int(block) != 64:
                raise ValueError("BW440 is n512/B64 only")
            self.kernel.launch(
                (matrix.shape[0] * 64, 1, 1),
                (256, 1, 1),
                (
                    matrix,
                    panel,
                    companion,
                    output,
                    int(active_start),
                    int(panel_rows),
                    int(bool(use_tf32x3)),
                ),
            )
        return launch


@contextmanager
def patched(kernel):
    original = sub._compact_symmetric_update_kernel
    sub._compact_symmetric_update_kernel = Adapter(kernel)
    try:
        yield
    finally:
        sub._compact_symmetric_update_kernel = original


def timed(function, repeats: int):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        result = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del result
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired_stage(leaf: torch.Tensor, kernel, pairs: int):
    baseline, candidate = [], []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        for use_candidate in order:
            clear_l2_cache()
            begin = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            begin.record()
            if use_candidate:
                with patched(kernel):
                    output = sub.dense_to_band32(
                        leaf, precision="tf32", save_panels=True
                    )
            else:
                output = sub.dense_to_band32(
                    leaf, precision="tf32", save_panels=True
                )
            end.record()
            end.synchronize()
            (candidate if use_candidate else baseline).append(
                begin.elapsed_time(end)
            )
            del output
    deltas = [b - a for a, b in zip(baseline, candidate)]
    return {
        "pairs": pairs,
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_delta_median_ms": statistics.median(deltas),
    }


@torch.no_grad()
def capture_dense2048_leaf():
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    original = sub.dense_to_band32
    captured = []

    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] == 512:
            captured.append(matrix)
        return original(matrix, *args, **kwargs)

    sub.dense_to_band32 = wrapper
    try:
        baseline_output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub.dense_to_band32 = original
    if not captured:
        raise RuntimeError("dense2048 did not expose an n512 dense-to-band leaf")
    return data, baseline_output, captured[0]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("results/bw440_cuda_symmetric_update.json"),
    )
    args = parser.parse_args()
    kernel = cuda_kernel()
    data, baseline_parent_output, leaf = capture_dense2048_leaf()
    baseline_stage_output = sub.dense_to_band32(
        leaf, precision="tf32", save_panels=True
    )
    with patched(kernel):
        candidate_stage_output = sub.dense_to_band32(
            leaf, precision="tf32", save_panels=True
        )
    torch.cuda.synchronize()
    difference = (candidate_stage_output[0] - baseline_stage_output[0]).abs()
    stage_ab = paired_stage(leaf, kernel, args.repeats)
    stage_gain = 1.0 - (
        stage_ab["candidate_median_ms"] / stage_ab["baseline_median_ms"]
    )
    result = {
        "device": torch.cuda.get_device_name(),
        "queue": "single default CUDA queue",
        "leaf_shape": list(leaf.shape),
        "band_max_abs_difference": float(difference.amax()),
        "band_mean_abs_difference": float(difference.mean()),
        "stage_ab": stage_ab,
        "stage_improvement_fraction": stage_gain,
        "baseline_parent_checker": check_implementation(data, baseline_parent_output),
    }
    # A non-winning stage cannot win the parent; avoid an expensive noisy A/B.
    if stage_gain >= 0.02:
        with patched(kernel):
            candidate_parent_output = sub.custom_kernel(data)
        torch.cuda.synchronize()
        result["candidate_parent_checker"] = check_implementation(
            data, candidate_parent_output
        )
    else:
        result["parent_ab"] = "skipped: dense-to-band stage failed 2% gate"
    result["decision"] = (
        "continue to parent" if stage_gain >= 0.02
        else "close raw CUDA conversion"
    )
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
