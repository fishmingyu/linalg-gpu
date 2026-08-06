"""E1559: parent A/B for the B8/512-thread FP16-shared n256 reducer."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research import e1558_n256_halfstore_block_sweep as sweep
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = sweep.EXPECTED
OUTPUT = ROOT / "results/e1559_n256_b8t512_parent_ab.json"
CANDIDATE = sweep.kernel(8, 512)
SHARED = sweep.shared_bytes(8)
ORIGINAL_DENSE = sub._e1521_reduce256_kernel
ORIGINAL_DENSE_SHARED = sub._E1521_REDUCE256_SHARED_BYTES
ORIGINAL_MIXED = sub._e208_reduce256_kernel
ORIGINAL_MIXED_SHARED = sub._E208_REDUCE256_SHARED_BYTES
ORIGINAL_DENSE_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton
ORIGINAL_MIXED_LEAF = sub._e208_dense1024_leaf_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextmanager
def patched(route, enabled):
    if enabled and route == "dense":
        sub._e507_dense1024_leaf_eigh_skip_newton = candidate_dense_leaf
    elif enabled and route == "mixed":
        sub._e208_dense1024_leaf_eigh = candidate_mixed_leaf
    try:
        yield
    finally:
        sub._e1521_reduce256_kernel = ORIGINAL_DENSE
        sub._E1521_REDUCE256_SHARED_BYTES = ORIGINAL_DENSE_SHARED
        sub._e208_reduce256_kernel = ORIGINAL_MIXED
        sub._E208_REDUCE256_SHARED_BYTES = ORIGINAL_MIXED_SHARED
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_DENSE_LEAF
        sub._e208_dense1024_leaf_eigh = ORIGINAL_MIXED_LEAF


@torch.no_grad()
def candidate_core(leaves, mixed):
    batch = leaves.shape[0]
    saved = torch.empty_like(leaves)
    diagonal = torch.empty((batch, 256), device=leaves.device)
    off = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
    CANDIDATE.launch((batch, 1, 1), (512, 1, 1),
                     (leaves, saved, diagonal, off, timers), shared_mem=SHARED)
    vectors = torch.empty_like(leaves); values = torch.empty_like(diagonal); workspace = torch.empty_like(leaves)
    solve = sub._e208_solve256_kernel() if mixed else sub._e743_dense1024_solve256_kernel()
    solve.launch((batch, 1, 1), (256, 1, 1), (diagonal, off, vectors, values, workspace))
    vectors = sub.repair_twisted256_adjacent(vectors, values, gap_threshold=1.0e-4)
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    return values, vectors


def candidate_dense_leaf(leaves):
    return candidate_core(leaves, False)


def candidate_mixed_leaf(leaves, *, final_newton=True, newton_precision="highest"):
    values, vectors = candidate_core(leaves, True)
    if final_newton:
        previous = torch.get_float32_matmul_precision(); torch.set_float32_matmul_precision(newton_precision)
        gram = vectors.mT @ vectors; gram.mul_(-0.5); gram.diagonal(dim1=-2, dim2=-1).add_(1.5); vectors = vectors @ gram
        torch.set_float32_matmul_precision(previous)
    return values, vectors


def matrix(route, rotation=None, cond=None):
    if route == "dense":
        declared = 75342 if rotation is None else _combine(75342, rotation)
        return generate_input(60, 1024, 2 if cond is None else cond,
                              benchmark_input_seed(declared), "dense")
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(data, route, enabled):
    with patched(route, enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited(data, route, enabled):
    calls = []
    original = torch.linalg.eigh
    def tracked(matrix, *args, **kwargs):
        calls.append(list(matrix.shape)); return original(matrix, *args, **kwargs)
    torch.linalg.eigh = tracked
    try:
        output = parent(data, route, enabled); torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return output, calls


def elapsed(fn):
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize(); del output
    return float(begin.elapsed_time(end))


def paired(a, b, pairs=40):
    for _ in range(5): a(); b()
    torch.cuda.synchronize()
    aa, bb, savings = [], [], []
    for index in range(pairs):
        order = (("a", a), ("b", b)) if not index & 1 else (("b", b), ("a", a))
        local = {name: elapsed(fn) for name, fn in order}
        aa.append(local["a"]); bb.append(local["b"]); savings.append(local["a"] - local["b"])
    return {
        "base_median_ms": statistics.median(aa), "candidate_median_ms": statistics.median(bb),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings), "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    result = {"experiment": "E1559 n256 B8/T512 parent A/B", "submission_sha256": EXPECTED, "routes": {}}
    for route in ("dense", "mixed"):
        actual = matrix(route)
        checks = []
        rotations = (None, 17, 5907, 99173, 20260703, 1, 2, 3) if route == "dense" else (None, 999, 17, 5907, 99173, 20260703, 1, 2, 3)
        for rotation in rotations:
            data = actual if rotation is None else matrix(route, rotation)
            base, base_calls = audited(data, route, False)
            candidate, calls = audited(data, route, True)
            row = {
                "rotation": rotation,
                "base_checker": list(check_implementation(data, base)),
                "candidate_checker": list(check_implementation(data, candidate)),
                "base_exact_calls": base_calls, "candidate_exact_calls": calls,
            }
            checks.append(row); print(route, row, flush=True)
            del data, base, candidate
        safe = all(row["candidate_checker"][0] and row["base_exact_calls"] == row["candidate_exact_calls"] for row in checks)
        timing = paired(lambda: parent(actual, route, False), lambda: parent(actual, route, True)) if safe else None
        result["routes"][route] = {"checks": checks, "timing": timing}
        print(route, timing, flush=True)
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__": main()
