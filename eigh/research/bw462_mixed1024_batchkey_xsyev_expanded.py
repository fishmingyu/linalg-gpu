"""Retest the five-group mixed1024 DAG with batch-keyed Xsyev handles.

BW430 alternated exact35 and exact24 through one cuSolver handle and observed a
large direction-dependent transition penalty.  This experiment gives each
batch size an independent lazy handle/workspace while keeping every launch on
the null/default CUDA queue, then repeats the complete parent A/B.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw430_mixed1024_grouped_profile import (
    expanded_grouped_candidate,
    paired_ab,
    strip_output,
)


class BatchKeyedXsyev:
    def __init__(self):
        self.solvers = {}

    def __call__(self, matrix: torch.Tensor):
        device_index = matrix.device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        key = (device_index, matrix.shape[-1], matrix.shape[0])
        solver = self.solvers.get(key)
        if solver is None:
            solver = sub._XsyevBatched(matrix.device, matrix.shape[-1])
            self.solvers[key] = solver
        return solver(matrix)

    def metadata(self):
        return {
            str(key): {
                "capacity": solver.capacity,
                "workspace_bytes": solver.workspace_bytes,
                "host_workspace_bytes": solver.host_workspace_bytes,
            }
            for key, solver in self.solvers.items()
        }


@contextmanager
def patched_solver(pool: BatchKeyedXsyev):
    original = sub._xsyev_batched_inplace
    sub._xsyev_batched_inplace = pool
    try:
        yield
    finally:
        sub._xsyev_batched_inplace = original


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/bw462_mixed1024_batchkey_xsyev_expanded.json"
        ),
    )
    args = parser.parse_args()
    declared_seed = 770002
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(declared_seed), "mixed"
    )
    pool = BatchKeyedXsyev()

    def candidate(local):
        with patched_solver(pool):
            return expanded_grouped_candidate(local)

    def production(local):
        with patched_solver(pool):
            return sub.custom_kernel(local)

    # paired_ab hardcodes sub.custom_kernel as its baseline, so keep the pool
    # installed around the complete loop.  Candidate calls nest harmlessly.
    with patched_solver(pool):
        record = paired_ab(data, candidate, pairs=args.pairs)
    output = candidate(data)
    checker = check_implementation(data, output)

    rotations = []
    if checker[0] and record["improvement_fraction"] >= 0.005:
        for global_seed in (17, 5907, 99173, 20260703):
            combined = _combine(declared_seed, global_seed)
            seed = benchmark_input_seed(combined)
            matrix = generate_input(60, 1024, 2, seed, "mixed")
            result = candidate(matrix)
            rotations.append(
                {
                    "global_seed": global_seed,
                    "declared_seed": combined,
                    "actual_seed": seed,
                    "checker": check_implementation(matrix, result),
                }
            )
    result = {
        "device": torch.cuda.get_device_name(),
        "queue": "single current/default CUDA queue; no stream API",
        "candidate_groups": [
            "dense",
            "repeated",
            "rowscale",
            "clustered",
            "exact",
        ],
        "parent_ab": strip_output(record),
        "checker": checker,
        "rotations": rotations,
        "solver_pool": pool.metadata(),
        "decision": (
            "promote for production audit"
            if checker[0]
            and record["improvement_fraction"] >= 0.005
            and rotations
            and all(row["checker"][0] for row in rotations)
            else "close"
        ),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
