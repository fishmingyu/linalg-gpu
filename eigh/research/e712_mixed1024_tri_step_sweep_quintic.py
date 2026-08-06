"""Sweep E549 split-four tridiagonal steps under the safe quintic repair."""

from __future__ import annotations

import functools
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e710_mixed1024_quintic_polar as base


sub = base.sub
ORIGINAL_QUINTIC = base.candidate_owned


@functools.cache
def tri_kernel(steps: int):
    name = f"e712_e549_tridiag_twisted1024_s{steps}_split4"
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", "__launch_bounds__(256, 1)")
        .replace(
            "for (int step = 0; step < 30; ++step)",
            f"for (int step = 0; step < {steps}; ++step)",
        )
        .replace("tridiag_twisted512", name)
    )
    original = '''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();

    if (eigen == 0) {'''
    split = '''    constexpr int SHARDS = 4;
    constexpr int EIGEN_PER_SHARD = 256;
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {'''
    if source.count(original) != 1:
        raise RuntimeError("E712 split4 source anchor changed")
    source = source.replace(original, split, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def tri_solve(matrix: torch.Tensor, steps: int):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    tri_kernel(steps).launch(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (matrix, vectors, values, workspace),
    )
    return vectors, values


@torch.no_grad()
def candidate_owned(matrix: torch.Tensor, steps: int):
    previous = sub._e549_tridiag_solve1024
    sub._e549_tridiag_solve1024 = (
        lambda local: tri_solve(local, steps)
    )
    try:
        return ORIGINAL_QUINTIC(matrix)
    finally:
        sub._e549_tridiag_solve1024 = previous


def elapsed(function) -> float:
    base.clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E712 mixed1024 split4 tridiagonal step sweep plus quintic",
        "submission_sha256": base.EXPECTED_HASH,
        "environment": base.assert_environment(),
        "variants": {},
    }
    parent_cases = [("actual", base.matrix_for())]
    for rotation in base.ROTATIONS:
        parent_cases.append((f"rotation_{rotation}", base.matrix_for(rotation)))
    parent_cases.append(
        (
            "historical_hard_effective_2026792",
            base.generate_input(60, 1024, 2, 2026792, "mixed"),
        )
    )
    exact_cases = [
        (label, data[base.profile_masks(data)[3]].contiguous())
        for label, data in parent_cases
    ]
    actual_exact = exact_cases[0][1]

    for steps in (32, 34, 36, 38, 40):
        records = []
        safe = True
        for label, data in exact_cases:
            output = candidate_owned(data, steps)
            checker = base.check_implementation(data, output)
            finite = base.finite(output)
            local_safe = bool(checker[0] and finite)
            records.append(
                {"label": label, "checker": checker, "finite": finite, "safe": local_safe}
            )
            safe = safe and local_safe
            del output
        timing = None
        if safe:
            for _ in range(3):
                output = candidate_owned(actual_exact, steps)
                del output
            samples = [
                elapsed(lambda steps=steps: candidate_owned(actual_exact, steps))
                for _ in range(12)
            ]
            timing = {
                "samples_ms": samples,
                "median_ms": statistics.median(samples),
                "minimum_ms": min(samples),
            }
        result["variants"][str(steps)] = {
            "safe_six_exact_cases": safe,
            "cases": records,
            "actual_exact_timing": timing,
        }
        print(
            f"steps={steps} safe={safe} timing={timing and timing['median_ms']}",
            flush=True,
        )

    result["submission_sha256_at_finish"] = base.source_hash()
    if result["submission_sha256_at_finish"] != base.EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e712_mixed1024_tri_step_sweep_quintic.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
