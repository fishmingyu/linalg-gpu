"""Sweep independent CTA sharding for the owned n1024 tridiagonal solve.

The production split4 kernel assigns 256 eigenpairs to each CTA.  Every
eigenpair has an independent Sturm bisection and twisted inverse iteration,
so smaller shards preserve its instruction order exactly while exposing more
CTAs to SM100.  This script is research-only and never edits submission.py.
"""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw483_tridiag40_split4_audit import exact_mask


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "e32721d57d742e5df45f1cad3a6ed5e6a80bfee4cb3a7246864b3ecdcb324e64"
ORIGINAL = sub._e549_tridiag_solve1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def sharded_kernel(shards: int):
    threads = 1024 // shards
    name = f"e619_tridiag1024_s42_split{shards}"
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", f"__launch_bounds__({threads}, 1)")
        .replace("for (int step = 0; step < 30; ++step)",
                 "for (int step = 0; step < 42; ++step)")
        .replace("tridiag_twisted512", name)
    )
    old = '''    const int batch = blockIdx.x;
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
    new = f'''    constexpr int SHARDS = {shards};
    constexpr int EIGEN_PER_SHARD = {threads};
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {{
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }}
    __syncthreads();

    if (threadIdx.x == 0) {{'''
    if source.count(old) != 1:
        raise RuntimeError("tridiagonal source anchor changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def launch(matrix: torch.Tensor, shards: int):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    threads = 1024 // shards
    sharded_kernel(shards).launch(
        (batch * shards, 1, 1),
        (threads, 1, 1),
        (matrix, vectors, values, workspace),
    )
    return vectors, values


def timed(function, repeats: int = 20):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    exact = data[exact_mask(data)].contiguous()
    captured = []

    def capture(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    sub._e549_tridiag_solve1024 = capture
    try:
        sub._e549_owned_exact1024(exact)
        torch.cuda.synchronize()
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL
    tridiagonal = captured[0]
    reference = ORIGINAL(tridiagonal)
    for shards in (4, 8, 16):
        candidate = launch(tridiagonal, shards)
        equal = torch.equal(reference[0], candidate[0]) and torch.equal(
            reference[1], candidate[1]
        )
        median, samples = timed(lambda: launch(tridiagonal, shards))
        print(
            f"split{shards} median={median:.6f} bitwise={equal} "
            f"samples={samples}", flush=True
        )

    # End-to-end numerical smoke test for the best occupancy candidate.
    sub._e549_tridiag_solve1024 = lambda matrix: launch(matrix, 8)
    try:
        output = sub._e549_owned_exact1024(exact)
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL
    print(f"split8_exact_check={check_implementation(exact, output)}", flush=True)


if __name__ == "__main__":
    main()
