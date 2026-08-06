"""E989A follow-up: exploit symmetry in the n32 Householder reduction.

The baseline prototype updates the complete trailing matrix even though only
one triangle is needed.  This variant mirrors lower-triangle reads for A*v and
assigns one trailing row to each warp, writing only columns <= row.
"""

from __future__ import annotations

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
import research.e989a_n32_split_parallel_tri as split


EXPECTED_HASH = split.EXPECTED_HASH
OUTPUT = ROOT / "results/e989a_n32_lower_triangle_reduction_bad6f6e3.json"


LOWER_SOURCE = split.REDUCE_SOURCE.replace(
    """          dot = a[(k + 1 + local_row) * P + (k + 1 + lane)]
              * reflectors[(k + 1 + lane) * N + k];""",
    """          const int global_row = k + 1 + local_row;
          const int global_column = k + 1 + lane;
          const float element = global_row >= global_column
              ? a[global_row * P + global_column]
              : a[global_column * P + global_row];
          dot = element * reflectors[(k + 1 + lane) * N + k];""",
).replace(
    """    for (int index = tid; index < m * m; index += 512) {
      const int row = index / m;
      const int column = index - row * m;
      const float vr = reflectors[(k + 1 + row) * N + k];
      const float vc = reflectors[(k + 1 + column) * N + k];
      a[(k + 1 + row) * P + (k + 1 + column)] -=
          vr * w[column] + w[row] * vc;
    }""",
    """    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
      const int row = warp + 16 * pass;
      if (row < m && lane <= row) {
        const int column = lane;
        const float vr = reflectors[(k + 1 + row) * N + k];
        const float vc = reflectors[(k + 1 + column) * N + k];
        a[(k + 1 + row) * P + (k + 1 + column)] -=
            vr * w[column] + w[row] * vc;
      }
    }""",
).replace("e989a_n32_reduce", "e989a_n32_reduce_lower")


def make_lower_reduce():
    name = "e989a_n32_reduce_lower"
    return sub.CUDAKernel(sub._fast_nvrtc_compile(LOWER_SOURCE, name), name)


def timing(function, repetitions=1000):
    for _ in range(10):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(9):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        for _ in range(repetitions):
            function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)) / repetitions)
    return {
        "median_ms": statistics.median(samples),
        "best_ms": min(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    full = split.make_reduce()
    lower = make_lower_reduce()
    tri_solve = split.make_solve(22, True)
    dense = generate_input(20, 32, 1, 42, "dense")
    work_full = torch.empty(
        (20, split.WORK_FLOATS), device=dense.device, dtype=dense.dtype
    )
    work_lower = torch.empty_like(work_full)
    split.reduce(full, dense, work_full)
    split.reduce(lower, dense, work_lower)
    result = {
        "experiment": "E989A lower-triangle n32 Householder reduction",
        "submission_sha256": digest,
        "workspace_max_abs_difference": float(
            (work_full - work_lower).abs().max().item()
        ),
        "checker": list(
            check_implementation(dense, split.solve_stage(tri_solve, work_lower))
        ),
        "full_reduce": timing(lambda: split.reduce(full, dense, work_full)),
        "lower_reduce": timing(lambda: split.reduce(lower, dense, work_lower)),
        "lower_end_to_end": timing(lambda: split.solve(lower, tri_solve, dense)),
        "jacobi_baseline": timing(lambda: sub._small_jacobi_eigh(dense)),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
