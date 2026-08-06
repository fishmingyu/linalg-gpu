"""E1000: cluster2 ownership for the LAPACK rank-96 rotate/order output.

Rank zero retains the exact production bitonic sort.  Its order and repair
slot map live in DSM; both CTAs then copy half of the output rows.  The target
is a bitwise-identical replacement for a memory-dominated one-CTA kernel.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e1000_lapack_rr96_cluster2_e33fa851.json"
NAME = "e1000_lapack_rr96_rotate_order_cluster2"
ORIGINAL = sub._lapack_rr96_rotate_order


SOURCE = rf'''
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

extern "C" __global__ __cluster_dims__(2, 1, 1) __launch_bounds__(256, 2)
void {NAME}(
    const float* __restrict__ base_q,
    const float* __restrict__ projected,
    const float* __restrict__ repaired,
    const long long* __restrict__ indices,
    const float* __restrict__ local_values,
    float* __restrict__ output_q,
    float* __restrict__ output_values,
    int batch) {{
  constexpr int N = 512;
  constexpr int R = 96;
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix = (int)blockIdx.x >> 1;
  const int tid = (int)threadIdx.x;
  if (matrix >= batch) return;
  const long long q_base = (long long)matrix * N * N;
  const long long repair_base = (long long)matrix * N * R;
  const long long index_base = (long long)matrix * R;

  __shared__ float sort_values[N];
  __shared__ int sort_sources[N];
  __shared__ int repair_slot[N];

  if (rank == 0) {{
    repair_slot[tid] = -1;
    repair_slot[tid + 256] = -1;
  }}
  cluster.sync();
  int* repair_slot0 = cluster.map_shared_rank(repair_slot, 0);
  float* sort_values0 = cluster.map_shared_rank(sort_values, 0);
  int* sort_sources0 = cluster.map_shared_rank(sort_sources, 0);
  if (rank == 0 && tid < R) {{
    const int column = (int)indices[index_base + tid];
    repair_slot[column] = tid;
  }}
  cluster.sync();

  if (rank == 0) {{
    #pragma unroll
    for (int half = 0; half < 2; ++half) {{
      const int column = tid + half * 256;
      const int slot = repair_slot[column];
      sort_values[column] = slot >= 0
          ? local_values[index_base + slot]
          : projected[q_base + (long long)column * N + column];
      sort_sources[column] = column;
    }}
    __syncthreads();
    for (int width = 2; width <= N; width <<= 1) {{
      for (int stride = width >> 1; stride > 0; stride >>= 1) {{
        const int group = tid / stride;
        const int offset = tid - group * stride;
        const int left = group * (2 * stride) + offset;
        const int right = left + stride;
        const float left_value = sort_values[left];
        const float right_value = sort_values[right];
        const int left_source = sort_sources[left];
        const int right_source = sort_sources[right];
        const bool ascending = (left & width) == 0;
        const bool greater = (left_value > right_value)
            || (left_value == right_value && left_source > right_source);
        const bool swap = ascending ? greater : !greater;
        if (swap) {{
          sort_values[left] = right_value;
          sort_values[right] = left_value;
          sort_sources[left] = right_source;
          sort_sources[right] = left_source;
        }}
        __syncthreads();
      }}
    }}
    #pragma unroll
    for (int half = 0; half < 2; ++half) {{
      const int column = tid + half * 256;
      output_values[(long long)matrix * N + column] = sort_values[column];
    }}
  }}
  cluster.sync();

  const int row_begin = rank * 256;
  const int row_end = row_begin + 256;
  #pragma unroll
  for (int half = 0; half < 2; ++half) {{
    const int output_column = tid + half * 256;
    const int source = sort_sources0[output_column];
    const int source_slot = repair_slot0[source];
    #pragma unroll 1
    for (int row = row_begin; row < row_end; ++row) {{
      output_q[q_base + (long long)row * N + output_column] = source_slot >= 0
          ? repaired[repair_base + (long long)row * R + source_slot]
          : base_q[q_base + (long long)row * N + source];
    }}
  }}
}}
'''


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def candidate(base_q, projected, repaired, indices, local_values):
    batch, n, _ = base_q.shape
    output_q = torch.empty_like(base_q)
    output_values = torch.empty((batch, n), device=base_q.device)
    kernel().launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (
            base_q,
            projected,
            repaired,
            indices,
            local_values,
            output_q,
            output_values,
            batch,
        ),
    )
    return output_q, output_values


CAPTURED = None


@torch.no_grad()
def capture_then_production(*args):
    global CAPTURED
    CAPTURED = tuple(args)
    return ORIGINAL(*args)


@contextmanager
def patched(function):
    old = sub._lapack_rr96_rotate_order
    sub._lapack_rr96_rotate_order = function
    try:
        yield
    finally:
        sub._lapack_rr96_rotate_order = old


def matrix() -> torch.Tensor:
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(data: torch.Tensor, use_candidate: bool):
    with patched(candidate if use_candidate else ORIGINAL):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix()
    with patched(capture_then_production):
        reference_parent = sub.custom_kernel(data)
    if CAPTURED is None:
        raise RuntimeError("rank96 stage was not captured")

    production_stage = ORIGINAL(*CAPTURED)
    candidate_stage = candidate(*CAPTURED)
    equivalence = {
        "q_bitwise": bool(torch.equal(production_stage[0], candidate_stage[0])),
        "l_bitwise": bool(torch.equal(production_stage[1], candidate_stage[1])),
        "q_max_abs": float((production_stage[0] - candidate_stage[0]).abs().amax()),
        "l_max_abs": float((production_stage[1] - candidate_stage[1]).abs().amax()),
    }
    del production_stage, candidate_stage

    stage_samples = {"production": [], "candidate": []}
    stage_savings = []
    for repeat in range(24):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        row = {}
        for use_candidate in order:
            label = "candidate" if use_candidate else "production"
            fn = candidate if use_candidate else ORIGINAL
            row[label] = elapsed(lambda f=fn: f(*CAPTURED))
            stage_samples[label].append(row[label])
        stage_savings.append(row["production"] - row["candidate"])
    stage = {
        "production_median_ms": statistics.median(stage_samples["production"]),
        "candidate_median_ms": statistics.median(stage_samples["candidate"]),
        "paired_saving_median_ms": statistics.median(stage_savings),
        "wins": sum(value > 0 for value in stage_savings),
        "pairs": 24,
        "samples_ms": stage_samples,
        "paired_savings_ms": stage_savings,
    }

    parent_result = None
    checker = None
    decision = "NO_GO_STAGE"
    if equivalence["q_bitwise"] and equivalence["l_bitwise"] and stage["paired_saving_median_ms"] >= 0.12:
        candidate_parent = parent(data, True)
        checker = list(check_implementation(data, candidate_parent))
        del candidate_parent
        samples = {"production": [], "candidate": []}
        savings = []
        for repeat in range(24):
            order = (False, True) if repeat % 2 == 0 else (True, False)
            row = {}
            for use_candidate in order:
                label = "candidate" if use_candidate else "production"
                row[label] = elapsed(lambda c=use_candidate: parent(data, c))
                samples[label].append(row[label])
            savings.append(row["production"] - row["candidate"])
            print(
                f"pair={repeat + 1:02d}/24 production={row['production']:.6f} "
                f"candidate={row['candidate']:.6f} save={savings[-1]:+.6f}",
                flush=True,
            )
        parent_result = {
            "production_median_ms": statistics.median(samples["production"]),
            "candidate_median_ms": statistics.median(samples["candidate"]),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "pairs": 24,
            "samples_ms": samples,
            "paired_savings_ms": savings,
        }
        decision = (
            "CONTINUE"
            if checker[0] and parent_result["paired_saving_median_ms"] >= 0.18
            else "NO_GO_PARENT"
        )

    result = {
        "experiment": "E1000 LAPACK rr96 cluster2 rotate/order",
        "submission_sha256": digest,
        "equivalence": equivalence,
        "stage": stage,
        "checker": checker,
        "parent": parent_result,
        "decision": decision,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"equivalence": equivalence, "stage": stage, "checker": checker, "parent": parent_result, "decision": decision}, indent=2), flush=True)


if __name__ == "__main__":
    main()
