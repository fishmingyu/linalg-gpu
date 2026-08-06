"""BW459: four-edge two-color MGS for E208's n256 repair cluster.

Production repairs accepted adjacent gaps serially.  Each accepted edge pays
three cluster barriers while only thread zero computes a CTA-local row dot.
This research-only kernel colors the adjacent-edge path with two parities and
assigns four disjoint edges per wave to the four warps in every CTA.  Warp
lanes reduce each CTA's 64 owned rows; rank-zero warp leaders sum the four DSM
partials.  Empty waves are skipped uniformly from the globally visible gap
predicate.  No production source is edited and all work uses the default
CUDA queue.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import statistics
from pathlib import Path
from typing import Any, Iterator

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
SPEC = ("dense1024", 60, 1024, 2, 75342, "dense")
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)
NAME = "bw459_repair_twisted256_two_color_w4"
SHARED_BYTES = (64 * 257 + 4) * 4
ORIGINAL_REPAIR = sub.repair_twisted256_adjacent


SOURCE = r'''
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

extern "C" __global__ __cluster_dims__(4, 1, 1)
__launch_bounds__(128, 1)
void bw459_repair_twisted256_two_color_w4(
    const float* __restrict__ input,
    const float* __restrict__ values,
    float* __restrict__ output,
    int batch,
    float gap_threshold) {
  constexpr int N = 256;
  constexpr int ROWS = 64;
  constexpr int PITCH = 257;
  constexpr int WARPS = 4;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix = blockIdx.x >> 2;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  if (matrix >= batch) return;
  const int first_row = rank * ROWS;
  const long long base = (long long)matrix * N * N;
  const float* spectrum = values + (long long)matrix * N;
  const float threshold = gap_threshold *
      fmaxf(spectrum[N - 1] - spectrum[0], 1.0e-30f);
  extern __shared__ float storage[];
  float* q = storage;
  float* partial = q + ROWS * PITCH;
  float* partial0 = cluster.map_shared_rank(partial, 0);

  for (int index = tid; index < ROWS * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    q[row * PITCH + column] =
        input[base + (long long)(first_row + row) * N + column];
  }
  cluster.sync();

  // A parity contains disjoint path edges.  Four warps process four edges
  // per wave, and every CTA uses the same edge-to-warp assignment.
  #pragma unroll
  for (int parity = 0; parity < 2; ++parity) {
    #pragma unroll 1
    for (int wave = 0; wave < 32; ++wave) {
      bool any = false;
      #pragma unroll
      for (int slot = 0; slot < WARPS; ++slot) {
        const int candidate = 1 + parity + 2 * (wave * WARPS + slot);
        if (candidate < N &&
            spectrum[candidate] - spectrum[candidate - 1] < threshold)
          any = true;
      }
      // The predicate depends only on the shared spectrum, so all cluster
      // threads take this branch uniformly without an extra barrier.
      if (!any) continue;

      const int column = 1 + parity + 2 * (wave * WARPS + warp);
      const bool active = column < N &&
          spectrum[column] - spectrum[column - 1] < threshold;
      float dot = 0.0f;
      if (active) {
        for (int row = lane; row < ROWS; row += 32)
          dot += q[row * PITCH + column - 1]
              * q[row * PITCH + column];
      }
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        dot += __shfl_down_sync(0xffffffff, dot, offset);
      if (lane == 0) partial[warp] = active ? dot : 0.0f;
      cluster.sync();

      if (rank == 0 && lane == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int owner = 0; owner < 4; ++owner) {
          float* remote = cluster.map_shared_rank(partial, owner);
          total += remote[warp];
        }
        partial[warp] = total;
      }
      cluster.sync();

      if (active) {
        const float total = partial0[warp];
        const float inverse = rsqrtf(
            fmaxf(1.0f - total * total, 1.0e-12f));
        for (int row = lane; row < ROWS; row += 32)
          q[row * PITCH + column] =
              (q[row * PITCH + column]
               - total * q[row * PITCH + column - 1]) * inverse;
      }
      cluster.sync();
    }
  }

  for (int index = tid; index < ROWS * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output[base + (long long)(first_row + row) * N + column] =
        q[row * PITCH + column];
  }
}
'''


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def candidate_repair(
    q: torch.Tensor,
    values: torch.Tensor,
    *,
    gap_threshold: float = 1.0e-3,
) -> torch.Tensor:
    output = torch.empty_like(q)
    kernel().launch(
        (q.shape[0] * 4, 1, 1),
        (128, 1, 1),
        (q, values, output, q.shape[0], float(gap_threshold)),
        shared_mem=SHARED_BYTES,
    )
    return output


@contextlib.contextmanager
def patched() -> Iterator[None]:
    original = sub.repair_twisted256_adjacent
    sub.repair_twisted256_adjacent = candidate_repair
    try:
        yield
    finally:
        sub.repair_twisted256_adjacent = original


def matrix_for(declared_seed: int = SPEC[4]):
    _, batch, n, cond, _, case = SPEC
    return generate_input(batch, n, cond, benchmark_input_seed(declared_seed), case)


@torch.no_grad()
def parent_call(matrix: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(matrix)
    with patched():
        return sub.custom_kernel(matrix)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = begin.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def paired(baseline, candidate, pairs: int) -> dict[str, Any]:
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", baseline), ("candidate", candidate))
        if pair % 2:
            order = tuple(reversed(order))
        local = {}
        for name, function in order:
            sample = elapsed(function)
            samples[name].append(sample)
            local[name] = sample
        deltas.append(local["candidate"] - local["production"])
    production = statistics.median(samples["production"])
    candidate_time = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": candidate_time,
        "speedup": production / candidate_time,
        "reduction_percent": 100.0 * (1.0 - candidate_time / production),
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@torch.no_grad()
def capture(matrix: torch.Tensor):
    captured: dict[str, torch.Tensor] = {}
    original_repair = sub.repair_twisted256_adjacent
    original_leaf = sub._e208_dense1024_leaf_eigh

    def repair_wrapper(q, values, *, gap_threshold=1.0e-3):
        if "raw_q" not in captured:
            captured["raw_q"] = q.clone()
            captured["values"] = values.clone()
            captured["gap_threshold"] = gap_threshold
        return original_repair(q, values, gap_threshold=gap_threshold)

    def leaf_wrapper(leaves):
        if "leaves" not in captured:
            captured["leaves"] = leaves.clone()
        return original_leaf(leaves)

    sub.repair_twisted256_adjacent = repair_wrapper
    sub._e208_dense1024_leaf_eigh = leaf_wrapper
    try:
        sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub.repair_twisted256_adjacent = original_repair
        sub._e208_dense1024_leaf_eigh = original_leaf
    return captured


@torch.no_grad()
def check_parent(matrix: torch.Tensor) -> dict[str, Any]:
    try:
        output = parent_call(matrix, True)
        good, message = check_implementation(matrix, output)
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        return {"passed": False, "message": "candidate raised", "error": repr(error)}


@torch.no_grad()
def evaluate(pairs: int, isolated_pairs: int) -> dict[str, Any]:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW459 requires the default CUDA stream")
    matrix = matrix_for()
    captured = capture(matrix)
    raw_q = captured["raw_q"]
    values = captured["values"]
    leaves = captured["leaves"]
    threshold = float(captured["gap_threshold"])
    production_repair = ORIGINAL_REPAIR(raw_q, values, gap_threshold=threshold)
    candidate_output = candidate_repair(raw_q, values, gap_threshold=threshold)
    torch.cuda.synchronize()
    span = values[:, -1] - values[:, 0]
    accepted = (values[:, 1:] - values[:, :-1]) < threshold * span[:, None].clamp_min(1.0e-30)
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "n256_cluster4_two_color_four_edges_per_wave",
        "capture": {
            "raw_q_shape": list(raw_q.shape),
            "leaf_shape": list(leaves.shape),
            "gap_threshold": threshold,
            "accepted_edges_total": int(accepted.sum().item()),
            "accepted_edges_per_matrix_mean": float(accepted.sum(dim=1).float().mean().item()),
            "accepted_edges_per_matrix_max": int(accepted.sum(dim=1).max().item()),
        },
        "repair_max_abs_diff": float(
            (candidate_output - production_repair).abs().amax().item()
        ),
        "repair_abs_vector_max_abs_diff": float(
            (candidate_output.abs() - production_repair.abs()).abs().amax().item()
        ),
        "repair_timing": paired(
            lambda: ORIGINAL_REPAIR(raw_q, values, gap_threshold=threshold),
            lambda: candidate_repair(raw_q, values, gap_threshold=threshold),
            isolated_pairs,
        ),
        "leaf_timing": paired(
            lambda: sub._e208_dense1024_leaf_eigh(leaves),
            lambda: leaf_candidate(leaves),
            isolated_pairs,
        ),
        "checker": check_parent(matrix),
        "parent_timing": paired(
            lambda: parent_call(matrix, False),
            lambda: parent_call(matrix, True),
            pairs,
        ),
        "rotations": [],
        "submission_modified": False,
    }
    del production_repair, candidate_output, raw_q, values, leaves
    for global_seed in ROTATION_GLOBAL_SEEDS:
        declared = _combine(SPEC[4], global_seed)
        local = matrix_for(declared)
        checked = check_parent(local)
        result["rotations"].append(
            {
                "global_seed": global_seed,
                "declared_seed": declared,
                "actual_seed": benchmark_input_seed(declared),
                "checker": checked,
            }
        )
        print("rotation", global_seed, checked["passed"], flush=True)
        del local
    result["decision"] = (
        "promote for integration audit"
        if result["checker"]["passed"]
        and all(row["checker"]["passed"] for row in result["rotations"])
        and result["parent_timing"]["speedup"] >= 1.005
        else "close: checker or half-percent parent gate failed"
    )
    return result


@torch.no_grad()
def leaf_candidate(leaves: torch.Tensor):
    with patched():
        return sub._e208_dense1024_leaf_eigh(leaves)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=15)
    parser.add_argument("--isolated-pairs", type=int, default=11)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw459_repair256_two_color.json",
    )
    args = parser.parse_args()
    result = evaluate(args.pairs, args.isolated_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "capture": result["capture"], "repair": result["repair_timing"], "leaf": result["leaf_timing"], "parent": result["parent_timing"]}, indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
