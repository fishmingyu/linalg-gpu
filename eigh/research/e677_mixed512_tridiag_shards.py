"""E677: shard independent n512 tridiagonal eigenpairs across CTAs.

The production kernel owns all 512 eigenpairs with one 512-thread CTA.  Each
thread executes an independent Sturm/twisted-vector recurrence, so assigning
contiguous eigenpair ranges to more CTAs changes neither arithmetic nor the
output layout.  This research harness sweeps occupancy without editing the
submission and promotes only bitwise-identical candidates.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "95a86d5d4d12cb5e8f8d65dd376e0a9bceb5a9b03f31b47f8af8b8cb84e3b278"
ORIGINAL_ACCESSOR = sub._e187_mixed_tridiag24_kernel
ROTATIONS = (17, 5907, 99173, 20260703)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def sharded_kernel(shards: int):
    if 512 % shards:
        raise ValueError(shards)
    threads = 512 // shards
    name = f"e677_mixed_tridiag_twisted512_s24_split{shards}"
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("__launch_bounds__(512, 1)", f"__launch_bounds__({threads}, 1)")
        .replace(
            "for (int step = 0; step < 30; ++step)",
            "for (int step = 0; step < 24; ++step)",
        )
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
        raise RuntimeError("n512 tridiagonal source anchor changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


class ShardedAdapter:
    def __init__(self, shards: int):
        self.shards = shards
        self.kernel = sharded_kernel(shards)

    def launch(self, grid, block, args, **kwargs):
        del grid, block
        count = args[0].shape[0]
        return self.kernel.launch(
            (count * self.shards, 1, 1),
            (512 // self.shards, 1, 1),
            args,
            **kwargs,
        )


@contextlib.contextmanager
def variant(shards: int):
    if shards == 1:
        yield
        return
    adapter = ShardedAdapter(shards)
    sub._e187_mixed_tridiag24_kernel = lambda: adapter
    try:
        yield
    finally:
        sub._e187_mixed_tridiag24_kernel = ORIGINAL_ACCESSOR


def matrix_for(global_seed=None):
    declared = 770001
    if global_seed is not None:
        declared = _combine(declared, global_seed)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def parent(matrix: torch.Tensor, shards: int):
    with variant(shards):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_tridiagonal(matrix: torch.Tensor):
    captured = []
    production = ORIGINAL_ACCESSOR()

    class Capture:
        def launch(self, grid, block, args, **kwargs):
            captured.append(args[0].clone())
            return production.launch(grid, block, args, **kwargs)

    sub._e187_mixed_tridiag24_kernel = lambda: Capture()
    try:
        sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._e187_mixed_tridiag24_kernel = ORIGINAL_ACCESSOR
    if not captured:
        raise RuntimeError("production parent did not launch the E187 solve")
    return captured[0]


@torch.no_grad()
def solve(matrix: torch.Tensor, shards: int):
    count = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((count, 512), device=matrix.device)
    workspace = torch.empty_like(matrix)
    if shards == 1:
        ORIGINAL_ACCESSOR().launch(
            (count, 1, 1), (512, 1, 1),
            (matrix, vectors, values, workspace),
        )
    else:
        ShardedAdapter(shards).launch(
            None, None, (matrix, vectors, values, workspace)
        )
    return vectors, values


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    result = float(begin.elapsed_time(end))
    del output
    return result


def paired(functions: dict[int, object], pairs: int):
    for function in functions.values():
        function(); function()
    torch.cuda.synchronize()
    baseline = functions[1]
    result = {}
    for shards, candidate in functions.items():
        if shards == 1:
            continue
        old_samples, new_samples, savings = [], [], []
        for index in range(pairs):
            order = (("old", baseline), ("new", candidate))
            if index & 1:
                order = tuple(reversed(order))
            row = {name: elapsed(function) for name, function in order}
            old_samples.append(row["old"])
            new_samples.append(row["new"])
            savings.append(row["old"] - row["new"])
        result[shards] = {
            "production_ms": statistics.median(old_samples),
            "candidate_ms": statistics.median(new_samples),
            "paired_saving_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "pairs": pairs,
            "production_samples": old_samples,
            "candidate_samples": new_samples,
            "paired_savings": savings,
        }
        print("timing", shards, result[shards], flush=True)
    return result


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual = matrix_for()
    tri = capture_tridiagonal(actual)
    production = solve(tri, 1)
    direct_checks = {}
    for shards in (2, 4, 8, 16):
        candidate = solve(tri, shards)
        direct_checks[shards] = {
            "vectors_bitwise": torch.equal(production[0], candidate[0]),
            "values_bitwise": torch.equal(production[1], candidate[1]),
        }
        print("direct", shards, direct_checks[shards], flush=True)
    stage = paired(
        {shards: (lambda shards=shards: solve(tri, shards))
         for shards in (1, 2, 4, 8, 16)},
        24,
    )
    eligible = [
        shards for shards in (2, 4, 8, 16)
        if all(direct_checks[shards].values())
    ]
    best = max(eligible, key=lambda shards: stage[shards]["paired_saving_ms"])
    checks = []
    for seed in (None,) + ROTATIONS:
        matrix = matrix_for(seed)
        production_output = parent(matrix, 1)
        candidate_output = parent(matrix, best)
        checker = check_implementation(matrix, candidate_output)
        parity = (
            torch.equal(production_output[0], candidate_output[0])
            and torch.equal(production_output[1], candidate_output[1])
        )
        checks.append({"seed": seed, "checker": checker, "bitwise": parity})
        print("check", seed, checker, "bitwise", parity, flush=True)
        if not checker[0] or not parity:
            break
    parent_timing = None
    if len(checks) == 5 and all(row["checker"][0] and row["bitwise"] for row in checks):
        parent_timing = paired(
            {1: lambda: parent(actual, 1), best: lambda: parent(actual, best)},
            32,
        )[best]
    result = {
        "experiment": "E677 mixed512 n512 tridiagonal eigenpair CTA shards",
        "source_hash": EXPECTED_HASH,
        "captured_shape": list(tri.shape),
        "direct_checks": direct_checks,
        "stage24": stage,
        "best_shards": best,
        "actual_and_rotations": checks,
        "parent32": parent_timing,
        "decision": (
            "GO" if parent_timing is not None
            and parent_timing["paired_saving_ms"] >= 0.2
            and parent_timing["wins"] >= 24 else "NO_GO"
        ),
        "source_hash_after": source_hash(),
    }
    path = ROOT / "results/e677_mixed512_tridiag_shards.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
