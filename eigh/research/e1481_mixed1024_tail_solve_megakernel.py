"""E1481: fuse the split B32 tail and four-way tridiagonal solve.

The production tail already launches one cluster4 per exact matrix.  Its four
cluster ranks map exactly to the four 256-eigenvalue shards in the following
twisted solver.  Append the unchanged Sturm/inverse-iteration arithmetic to
the tail kernel, publish the final tridiagonal with a cluster fence, and remove
the separate whole-grid solve boundary.  This stays on the default queue and
does not introduce input-dependent dispatch.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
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
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1481_mixed1024_tail_solve_megakernel.json"
NAME = "e1481_b32_tail_twisted1024_fused"
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024
ORIGINAL_SOLVE = sub._e549_tridiag_solve1024
_FUSED = None


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def fused_source():
    source = sub._e1208_b32_tail_source()
    source = source.replace(sub._E1208_B32_TAIL_NAME, NAME, 1)
    cluster_attribute = (
        'extern "C" __global__ __cluster_dims__(4, 1, 1)'
    )
    bounded_attribute = (
        'extern "C" __global__ __cluster_dims__(4, 1, 1)\n'
        '__launch_bounds__(1024, 1)'
    )
    if source.count(cluster_attribute) != 1:
        raise RuntimeError("tail cluster attribute changed")
    source = source.replace(cluster_attribute, bounded_attribute, 1)
    old_signature = """    float* __restrict__ matrices,
    float* __restrict__ reflectors
) {"""
    new_signature = """    float* __restrict__ matrices,
    float* __restrict__ reflectors,
    float* __restrict__ eigenvectors,
    float* __restrict__ eigenvalues,
    float* __restrict__ left_workspace
) {"""
    if source.count(old_signature) != 1:
        raise RuntimeError("tail signature changed")
    source = source.replace(old_signature, new_signature, 1)

    tail = """        if (!diamond_first) cluster.sync();
    }
}
"""
    fused = r'''        if (!diamond_first) cluster.sync();
    }

    // A kernel boundary previously made every matrix wait for the complete
    // tail grid.  The cluster fence is sufficient here: each rank then owns
    // the same 256-eigenvalue shard as the production split4 solver.
    __threadfence();
    cluster.sync();
    __shared__ float tri_diagonal[n];
    __shared__ float tri_off[n];
    __shared__ float tri_bounds[2];
    if (tid < n) {
        tri_diagonal[tid] = matrices[
            matrix_base + (long long)tid * n + tid];
        tri_off[tid] = tid + 1 < n ? matrices[
            matrix_base + (long long)(tid + 1) * n + tid] : 0.0f;
    }
    __syncthreads();
    if (tid == 0) {
        float lower_bound = tri_diagonal[0] - fabsf(tri_off[0]);
        float upper_bound = tri_diagonal[0] + fabsf(tri_off[0]);
        for (int i = 1; i < n; ++i) {
            const float radius = fabsf(tri_off[i - 1])
                + (i + 1 < n ? fabsf(tri_off[i]) : 0.0f);
            lower_bound = fminf(
                lower_bound, tri_diagonal[i] - radius);
            upper_bound = fmaxf(
                upper_bound, tri_diagonal[i] + radius);
        }
        tri_bounds[0] = lower_bound;
        tri_bounds[1] = upper_bound;
    }
    __syncthreads();

    if (tid < 256) {
        const int eigen = rank * 256 + tid;
        float lower_bound = tri_bounds[0];
        float upper_bound = tri_bounds[1];
        #pragma unroll 1
        for (int step = 0; step < 42; ++step) {
            const float shift = 0.5f * (lower_bound + upper_bound);
            float sturm_pivot = tri_diagonal[0] - shift;
            int count = sturm_pivot < 0.0f;
            #pragma unroll 1
            for (int row = 1; row < n; ++row) {
                if (fabsf(sturm_pivot) < 1.0e-12f)
                    sturm_pivot = copysignf(
                        1.0e-12f,
                        sturm_pivot == 0.0f ? -1.0f : sturm_pivot);
                sturm_pivot = tri_diagonal[row] - shift
                    - tri_off[row - 1] * tri_off[row - 1] / sturm_pivot;
                count += sturm_pivot < 0.0f;
            }
            if (count <= eigen) lower_bound = shift;
            else upper_bound = shift;
        }
        const float lambda = 0.5f * (lower_bound + upper_bound);
        eigenvalues[(long long)batch * n + eigen] = lambda;

        const long long workspace_base =
            (long long)batch * n * n;
        float solve_pivot = tri_diagonal[0] - lambda;
        if (fabsf(solve_pivot) < 1.0e-10f)
            solve_pivot = copysignf(1.0e-10f, solve_pivot);
        left_workspace[workspace_base + eigen] = solve_pivot;
        for (int row = 1; row < n; ++row) {
            const float previous = left_workspace[
                workspace_base + (long long)(row - 1) * n + eigen];
            solve_pivot = tri_diagonal[row] - lambda
                - tri_off[row - 1] * tri_off[row - 1] / previous;
            if (fabsf(solve_pivot) < 1.0e-10f)
                solve_pivot = copysignf(1.0e-10f, solve_pivot);
            left_workspace[
                workspace_base + (long long)row * n + eigen] = solve_pivot;
        }
        solve_pivot = tri_diagonal[n - 1] - lambda;
        if (fabsf(solve_pivot) < 1.0e-10f)
            solve_pivot = copysignf(1.0e-10f, solve_pivot);
        eigenvectors[
            matrix_base + (long long)(n - 1) * n + eigen] = solve_pivot;
        for (int row = n - 2; row >= 0; --row) {
            const float next = eigenvectors[
                matrix_base + (long long)(row + 1) * n + eigen];
            solve_pivot = tri_diagonal[row] - lambda
                - tri_off[row] * tri_off[row] / next;
            if (fabsf(solve_pivot) < 1.0e-10f)
                solve_pivot = copysignf(1.0e-10f, solve_pivot);
            eigenvectors[
                matrix_base + (long long)row * n + eigen] = solve_pivot;
        }

        int twist = 0;
        float gamma0 = tri_diagonal[0] - lambda;
        gamma0 -= tri_off[0] * tri_off[0]
            / eigenvectors[matrix_base + n + eigen];
        float minimum = fabsf(gamma0);
        for (int row = 1; row < n; ++row) {
            float gamma = tri_diagonal[row] - lambda
                - tri_off[row - 1] * tri_off[row - 1]
                    / left_workspace[
                        workspace_base + (long long)(row - 1) * n + eigen];
            if (row + 1 < n)
                gamma -= tri_off[row] * tri_off[row]
                    / eigenvectors[
                        matrix_base + (long long)(row + 1) * n + eigen];
            if (fabsf(gamma) < minimum) {
                minimum = fabsf(gamma);
                twist = row;
            }
        }
        eigenvectors[matrix_base + (long long)twist * n + eigen] = 1.0f;
        for (int row = twist - 1; row >= 0; --row) {
            eigenvectors[matrix_base + (long long)row * n + eigen] =
                -tri_off[row]
                / left_workspace[
                    workspace_base + (long long)row * n + eigen]
                * eigenvectors[
                    matrix_base + (long long)(row + 1) * n + eigen];
        }
        for (int row = twist + 1; row < n; ++row) {
            eigenvectors[matrix_base + (long long)row * n + eigen] =
                -tri_off[row - 1]
                / eigenvectors[
                    matrix_base + (long long)row * n + eigen]
                * eigenvectors[
                    matrix_base + (long long)(row - 1) * n + eigen];
        }
        float norm2 = 0.0f;
        for (int row = 0; row < n; ++row) {
            const float x = eigenvectors[
                matrix_base + (long long)row * n + eigen];
            norm2 += x * x;
        }
        const float inverse = rsqrtf(norm2);
        for (int row = 0; row < n; ++row)
            eigenvectors[matrix_base + (long long)row * n + eigen]
                *= inverse;
    }
}
'''
    if source.count(tail) != 1:
        raise RuntimeError("tail epilogue changed")
    return source.replace(tail, fused, 1)


@lru_cache(maxsize=1)
def fused_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(fused_source(), NAME), NAME)


@torch.no_grad()
def candidate_chase(matrix):
    global _FUSED
    batch = matrix.shape[0]
    output = matrix.clone()
    reflectors = torch.empty(
        (batch, 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    sub._e1208_b32_main_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (batch, tiles, tiles), (32, 8, 1), (output, batch)
    )
    fused_kernel().launch(
        (batch * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors, vectors, values, workspace),
    )
    _FUSED = (output.data_ptr(), vectors, values, workspace)
    return output, reflectors


@torch.no_grad()
def candidate_solve(matrix):
    global _FUSED
    if _FUSED is None or _FUSED[0] != matrix.data_ptr():
        raise RuntimeError("fused solve did not receive its chase output")
    _, vectors, values, workspace = _FUSED
    _FUSED = None
    return vectors, values


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = (
        candidate_chase if enabled else ORIGINAL_CHASE
    )
    sub._e549_tridiag_solve1024 = candidate_solve if enabled else ORIGINAL_SOLVE
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE
        sub._e549_tridiag_solve1024 = ORIGINAL_SOLVE


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(base, candidate, pairs=16):
    for function in (base, candidate, candidate, base):
        output = function()
        del output
    rows = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(function) for name, function in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(
            row["candidate"] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    captured = []

    def capture_band(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL_CHASE(matrix)

    sub._e549_band32_to_tridiagonal_n1024 = capture_band
    try:
        baseline_parent = sub.custom_kernel(data)
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} exact waves")
    band = captured[0]

    def base_stage():
        tri, reflectors = ORIGINAL_CHASE(band)
        vectors, values = ORIGINAL_SOLVE(tri)
        return tri, reflectors, vectors, values

    def candidate_stage():
        tri, reflectors = candidate_chase(band)
        vectors, values = candidate_solve(tri)
        return tri, reflectors, vectors, values

    reference = base_stage()
    trial = candidate_stage()
    equality = {
        "tridiagonal_bitwise": bool(torch.equal(reference[0], trial[0])),
        "reflectors_bitwise": bool(torch.equal(reference[1], trial[1])),
        "vectors_bitwise": bool(torch.equal(reference[2], trial[2])),
        "values_bitwise": bool(torch.equal(reference[3], trial[3])),
        "vectors_max_abs": float((reference[2] - trial[2]).abs().amax()),
        "values_max_abs": float((reference[3] - trial[3]).abs().amax()),
    }
    del reference, trial
    stage = paired(base_stage, candidate_stage, 16)

    def parent(enabled):
        with patched(enabled):
            return sub.custom_kernel(data)

    trial_parent = parent(True)
    checker = list(check_implementation(data, trial_parent))
    parent_difference = {
        "q_bitwise": bool(torch.equal(baseline_parent[0], trial_parent[0])),
        "l_bitwise": bool(torch.equal(baseline_parent[1], trial_parent[1])),
        "q_max_abs": float((baseline_parent[0] - trial_parent[0]).abs().amax()),
        "l_max_abs": float((baseline_parent[1] - trial_parent[1]).abs().amax()),
    }
    parent_timing = (
        paired(lambda: parent(False), lambda: parent(True), 16)
        if checker[0] and stage["paired_saving_median_ms"] >= 0.10
        else None
    )
    result = {
        "experiment": "E1481 B32 tail plus twisted solve megakernel",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "band_shape": list(band.shape),
        "equality": equality,
        "stage": stage,
        "checker": checker,
        "parent_difference": parent_difference,
        "parent": parent_timing,
        "decision": "CONTINUE_ROBUSTNESS" if parent_timing else "NO_GO_STAGE",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
