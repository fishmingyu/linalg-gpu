"""Combine 40 tridiagonal steps with E710's safe quintic polar repair."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from research import e710_mixed1024_quintic_polar as base


sub = base.sub
ORIGINAL_QUINTIC = base.candidate_owned
ORIGINAL_OWNED = base.ORIGINAL_OWNED


@functools.cache
def tri40_kernel():
    name = "e711_e549_tridiag_twisted1024_s40_split4"
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", "__launch_bounds__(256, 1)")
        .replace(
            "for (int step = 0; step < 30; ++step)",
            "for (int step = 0; step < 40; ++step)",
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
        raise RuntimeError("E711 split4 source anchor changed")
    source = source.replace(original, split, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def tri40_solve(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    tri40_kernel().launch(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (matrix, vectors, values, workspace),
    )
    return vectors, values


@torch.no_grad()
def candidate_owned(matrix: torch.Tensor):
    previous = sub._e549_tridiag_solve1024
    sub._e549_tridiag_solve1024 = tri40_solve
    try:
        return ORIGINAL_QUINTIC(matrix)
    finally:
        sub._e549_tridiag_solve1024 = previous


@contextmanager
def install_candidate():
    previous = base.candidate_owned
    base.candidate_owned = candidate_owned
    try:
        yield
    finally:
        base.candidate_owned = previous


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E711 mixed1024 exact31 tri40 plus quintic polar",
        "submission_sha256": base.EXPECTED_HASH,
        "environment": base.assert_environment(),
        "cases": [],
    }
    actual = base.matrix_for()
    cases = [("actual", actual)]
    for rotation in base.ROTATIONS:
        cases.append((f"rotation_{rotation}", base.matrix_for(rotation)))
    # The historical one-cubic-step screen failed here with orthogonality 139.
    hard = base.generate_input(60, 1024, 2, 2026792, "mixed")
    cases.append(("historical_hard_effective_2026792", hard))

    all_safe = True
    with install_candidate():
        for label, data in cases:
            production = base.audit(data, False)
            candidate = base.audit(data, True)
            fallback_equal = (
                production["parent"]["fallback_indices"]
                == candidate["parent"]["fallback_indices"]
            )
            safe = bool(
                candidate["exact"]["checker"][0]
                and candidate["exact"]["finite"]
                and candidate["parent"]["checker"][0]
                and candidate["parent"]["finite"]
                and fallback_equal
            )
            result["cases"].append(
                {
                    "label": label,
                    "production": production,
                    "candidate": candidate,
                    "fallback_mask_equal": fallback_equal,
                    "safe": safe,
                }
            )
            all_safe = all_safe and safe
            print(
                f"{label} safe={safe} exact={candidate['exact']['checker']} "
                f"parent={candidate['parent']['checker']} fallback_equal={fallback_equal}",
                flush=True,
            )

        if all_safe:
            result["exact24"] = base.paired(actual, use_parent=False, pairs=24)
            result["parent32"] = base.paired(actual, use_parent=True, pairs=32)

    timing = result.get("parent32")
    result["gates"] = {
        "strict_finite_fallback_equal_six_cases": all_safe,
        "parent_saving_at_least_0_3_ms": bool(
            timing and timing["median_paired_saving_ms"] >= 0.3
        ),
        "candidate_wins_at_least_20_of_32": bool(
            timing and timing["candidate_wins"] >= 20
        ),
    }
    result["decision"] = (
        "GO_BROAD_AUDIT" if all(result["gates"].values()) else "NO_GO"
    )
    result["submission_sha256_at_finish"] = base.source_hash()
    if result["submission_sha256_at_finish"] != base.EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e711_mixed1024_tri40_quintic.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"decision": result["decision"], "gates": result["gates"]}, indent=2))


if __name__ == "__main__":
    main()
