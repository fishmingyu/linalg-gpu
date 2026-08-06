"""E1430: n1024 split4 Sturm bisection depth sweep."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1393_exact31_dense_owned_refresh as screen
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = screen.EXPECTED
OUTPUT = ROOT / "results/e1430_tridiag1024_sturm_depth.json"
ORIGINAL_SOLVE = sub._e549_tridiag_solve1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def kernel(steps):
    name = f"e1430_tridiag1024_split4_s{steps}"
    source = (sub._TRIDIAG_TWISTED512_SOURCE
              .replace("constexpr int N = 512;", "constexpr int N = 1024;")
              .replace("__launch_bounds__(512, 1)",
                       "__launch_bounds__(256, 1)")
              .replace("for (int step = 0; step < 30; ++step)",
                       f"for (int step = 0; step < {steps}; ++step)")
              .replace("tridiag_twisted512", name))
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
        raise RuntimeError("split4 source anchor changed")
    source = source.replace(original, split, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def solve(matrix, steps):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    kernel(steps).launch(
        (batch * 4, 1, 1), (256, 1, 1),
        (matrix, vectors, values, workspace),
    )
    return vectors, values


@contextmanager
def patched(steps):
    sub._e549_tridiag_solve1024 = lambda matrix: solve(matrix, steps)
    try:
        yield
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL_SOLVE


@torch.no_grad()
def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    exact, _, _ = screen.exact_input_and_profiles()
    native = sub._e549_native_band32_mask(exact)
    reduced, _ = sub.dense_to_band32(
        exact[~native].contiguous(), precision="tf32", save_panels=False,
        symmetric_update=True, cluster_gram=True,
    )
    band = torch.cat((reduced, exact[native].contiguous()), dim=0)
    tridiagonal, _ = sub._e549_band32_to_tridiagonal_n1024(band)
    rows = []
    for steps in (32, 34, 35, 36, 37, 38, 42):
        if steps < 42:
            kernel(steps)
        with patched(steps) if steps < 42 else nullcontext():
            output = sub._e549_owned_exact1024(exact)
            checker = list(check_implementation(exact, output))
            samples = [
                elapsed(lambda s=steps: solve(tridiagonal, s)
                        if s < 42 else ORIGINAL_SOLVE(tridiagonal))
                for _ in range(9)
            ]
        row = {
            "steps": steps,
            "checker": checker,
            "solve_samples_ms": samples,
            "solve_median_ms": statistics.median(samples),
        }
        rows.append(row)
        print(json.dumps(row, indent=2), flush=True)
    OUTPUT.write_text(json.dumps({
        "experiment": "E1430 tridiag1024 Sturm depth",
        "submission_sha256": EXPECTED,
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
