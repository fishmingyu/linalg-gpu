"""E679: shard-local Sturm intervals for the n512 mixed exact solve.

E677 exposes 16 independent 32-eigenpair CTAs.  This experiment first finds
safe lower/upper rank boundaries per CTA, then bisects each eigenvalue inside
that narrower interval.  It trades two short boundary recurrences for fewer
recurrences in all 32 eigenpair threads.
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
SHARDS = 16
THREADS = 32


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def kernel(boundary_steps: int, local_steps: int):
    name = f"e679_tri512_split16_b{boundary_steps}_l{local_steps}"
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("__launch_bounds__(512, 1)", "__launch_bounds__(32, 1)")
        .replace("tridiag_twisted512", name)
    )
    old_head = '''    const int batch = blockIdx.x;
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
    new_head = '''    constexpr int SHARDS = 16;
    constexpr int EIGEN_PER_SHARD = 32;
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    __shared__ float narrow[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {'''
    if source.count(old_head) != 1:
        raise RuntimeError("head anchor changed")
    source = source.replace(old_head, new_head, 1)
    old_loop = '''    float lower = bounds[0];
    float upper = bounds[1];
    #pragma unroll 1
    for (int step = 0; step < 30; ++step) {'''
    new_loop = f'''    if (threadIdx.x < 2) {{
        float edge_lower = bounds[0];
        float edge_upper = bounds[1];
        const int edge_eigen = shard * EIGEN_PER_SHARD
            + (threadIdx.x == 0 ? 0 : EIGEN_PER_SHARD - 1);
        #pragma unroll 1
        for (int step = 0; step < {boundary_steps}; ++step) {{
            const float shift = 0.5f * (edge_lower + edge_upper);
            float pivot = diagonal[0] - shift;
            int count = pivot < 0.0f;
            #pragma unroll 1
            for (int row = 1; row < N; ++row) {{
                if (fabsf(pivot) < 1.0e-12f)
                    pivot = copysignf(
                        1.0e-12f, pivot == 0.0f ? -1.0f : pivot);
                pivot = diagonal[row] - shift
                    - off[row - 1] * off[row - 1] / pivot;
                count += pivot < 0.0f;
            }}
            if (count <= edge_eigen) edge_lower = shift;
            else edge_upper = shift;
        }}
        narrow[threadIdx.x] = threadIdx.x == 0
            ? edge_lower : edge_upper;
    }}
    __syncthreads();
    float lower = narrow[0];
    float upper = narrow[1];
    #pragma unroll 1
    for (int step = 0; step < {local_steps}; ++step) {{'''
    if source.count(old_loop) != 1:
        raise RuntimeError("loop anchor changed")
    source = source.replace(old_loop, new_loop, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


class Adapter:
    def __init__(self, boundary_steps: int, local_steps: int):
        self.kernel = kernel(boundary_steps, local_steps)

    def launch(self, grid, block, args, **kwargs):
        del grid, block
        return self.kernel.launch(
            (args[0].shape[0] * SHARDS, 1, 1),
            (THREADS, 1, 1), args, **kwargs,
        )


@contextlib.contextmanager
def variant(config):
    if config is None:
        yield
        return
    adapter = Adapter(*config)
    sub._e187_mixed_tridiag24_kernel = lambda: adapter
    try:
        yield
    finally:
        sub._e187_mixed_tridiag24_kernel = ORIGINAL_ACCESSOR


def matrix_for(global_seed=None):
    declared = 770001 if global_seed is None else _combine(770001, global_seed)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(matrix, config):
    with variant(config):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def capture_tri(matrix):
    captured = []
    production = ORIGINAL_ACCESSOR()
    class Capture:
        def launch(self, grid, block, args, **kwargs):
            captured.append(args[0].clone())
            return production.launch(grid, block, args, **kwargs)
    sub._e187_mixed_tridiag24_kernel = lambda: Capture()
    try:
        sub.custom_kernel(matrix); torch.cuda.synchronize()
    finally:
        sub._e187_mixed_tridiag24_kernel = ORIGINAL_ACCESSOR
    return captured[0]


@torch.no_grad()
def solve(matrix, config):
    count = matrix.shape[0]
    q = torch.empty_like(matrix)
    l = torch.empty((count, 512), device=matrix.device)
    work = torch.empty_like(matrix)
    if config is None:
        ORIGINAL_ACCESSOR().launch(
            (count, 1, 1), (512, 1, 1), (matrix, q, l, work)
        )
    else:
        Adapter(*config).launch(None, None, (matrix, q, l, work))
    return q, l


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs):
    old(); new(); new(); old(); torch.cuda.synchronize()
    old_values, new_values, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1: order = tuple(reversed(order))
        row = {name: elapsed(fn) for name, fn in order}
        old_values.append(row["old"]); new_values.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "old_ms": statistics.median(old_values),
        "new_ms": statistics.median(new_values),
        "saving_ms": statistics.median(savings),
        "wins": sum(x > 0 for x in savings), "pairs": pairs,
        "old_samples": old_values, "new_samples": new_values,
        "savings": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    actual = matrix_for()
    tri = capture_tri(actual)
    production = solve(tri, None)
    configs = ((6, 21), (8, 20), (8, 21), (10, 20), (12, 20))
    rows = {}
    for config in configs:
        candidate = solve(tri, config)
        finite = bool(torch.isfinite(candidate[0]).all() and torch.isfinite(candidate[1]).all())
        maximum_q = float((production[0] - candidate[0]).abs().amax())
        maximum_l = float((production[1] - candidate[1]).abs().amax())
        timing = paired(
            lambda: solve(tri, None), lambda config=config: solve(tri, config), 20
        )
        rows[str(config)] = {
            "finite": finite, "max_q_delta": maximum_q,
            "max_l_delta": maximum_l, "stage20": timing,
        }
        print(config, rows[str(config)], flush=True)
    eligible = [c for c in configs if rows[str(c)]["finite"]]
    best = max(eligible, key=lambda c: rows[str(c)]["stage20"]["saving_ms"])
    checks = []
    for seed in (None, 17, 5907, 99173, 20260703):
        matrix = matrix_for(seed)
        output = parent(matrix, best)
        check = check_implementation(matrix, output)
        checks.append({"seed": seed, "checker": check})
        print("check", seed, check, flush=True)
        if not check[0]: break
    parent32 = None
    if len(checks) == 5 and all(r["checker"][0] for r in checks):
        parent32 = paired(
            lambda: parent(actual, None), lambda: parent(actual, best), 32
        )
        print("parent", parent32, flush=True)
    result = {
        "experiment": "E679 shard-local Sturm intervals",
        "source_hash": EXPECTED_HASH, "tri_shape": list(tri.shape),
        "rows": rows, "best": list(best), "checks": checks,
        "parent32": parent32,
        "decision": "GO" if parent32 and parent32["saving_ms"] >= 0.3
        and parent32["wins"] >= 24 else "NO_GO",
        "source_hash_after": source_hash(),
    }
    (ROOT / "results/e679_mixed512_shard_interval.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
