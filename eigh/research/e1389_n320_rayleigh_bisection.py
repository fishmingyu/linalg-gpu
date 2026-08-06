"""E1389: shorten n320 Sturm bisection and recover values by Rayleigh quotient."""

from __future__ import annotations

from contextlib import contextmanager
from functools import cache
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
EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1389_n320_rayleigh_bisection.json"
ORIGINAL = sub._e147_solve320_kernel
STEPS = (21, 22)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@cache
def solve_kernel(steps: int):
    name = f"e1389_n320_solve_s{steps}_rayleigh"
    source = sub._e147_solve320_source()
    source = sub._parallelize_n176_adjacent_mgs(source)
    if source.count("local_eigen += 16") != 1:
        raise RuntimeError("MGS stride anchor changed")
    source = source.replace("local_eigen += 16", "local_eigen += 32", 1)
    if source.count("step < 23") != 1:
        raise RuntimeError("Sturm step anchor changed")
    source = source.replace("step < 23", f"step < {steps}", 1)
    timer = "  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();"
    if source.count(timer) != 1:
        raise RuntimeError("post-MGS timer anchor changed")
    correction = r'''  // The twisted vector is already normalized.  One
  // tridiagonal Rayleigh quotient replaces several division-heavy Sturm
  // passes and also accounts for the adjacent-pair MGS correction.
  cluster.sync();
  if (tid < HALF) {
    const int local_eigen = tid;
    const int eigen_column = first_row + local_eigen;
    float previous = q[local_eigen];
    float value = diagonal[0] * previous * previous;
    #pragma unroll 1
    for (int row = 1; row < N; ++row) {
      const float current = q[row * HALF + local_eigen];
      value = fmaf(diagonal[row] * current, current, value);
      value = fmaf(2.0f * off_diagonal[row - 1] * previous,
                   current, value);
      previous = current;
    }
    partial[local_eigen] = value;
  }
  __syncthreads();
  if (tid < HALF) {
    const int eigen_column = first_row + tid;
    const float original = output_l[matrix_id * N + eigen_column];
    const float lower = eigen_column > 0
        ? 0.5f * (output_l[matrix_id * N + eigen_column - 1] + original)
        : -3.402823466e38f;
    const float upper = eigen_column + 1 < N
        ? 0.5f * (original + output_l[matrix_id * N + eigen_column + 1])
        : 3.402823466e38f;
    partial[tid] = fminf(upper, fmaxf(lower, partial[tid]));
  }
  // All ranks must finish reading the original sorted spectrum before any
  // rank publishes corrected values, especially at the 159/160 boundary.
  cluster.sync();
  if (tid < HALF)
    output_l[matrix_id * N + first_row + tid] = partial[tid];
  cluster.sync();
'''
    source = source.replace(timer, correction + timer, 1)
    source = source.replace(sub._E147_SOLVE320_NAME, name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def policy(steps: int | None):
    sub._e147_solve320_kernel = ORIGINAL if steps is None else lambda: solve_kernel(steps)
    try:
        yield
    finally:
        sub._e147_solve320_kernel = ORIGINAL


def matrix(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(data, steps):
    with policy(steps):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_leaf(data):
    captured = {}
    original = sub.owned_eigh_n320

    def wrapper(matrix):
        captured["matrix"] = matrix.detach().clone()
        return original(matrix)

    sub.owned_eigh_n320 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = original
    return captured["matrix"]


@torch.no_grad()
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


@torch.no_grad()
def paired(baseline, candidate, pairs=20):
    baseline(); candidate(); torch.cuda.synchronize()
    base, cand, delta = [], [], []
    for index in range(pairs):
        row = {}
        order = ((None, baseline), (1, candidate))
        if index & 1:
            order = tuple(reversed(order))
        for key, function in order:
            row[key] = elapsed(function)
        base.append(row[None]); cand.append(row[1]); delta.append(row[None] - row[1])
    return {
        "baseline_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(cand),
        "paired_saving_median_ms": statistics.median(delta),
        "wins": sum(value > 0 for value in delta),
        "pairs": pairs,
        "baseline_ms": base,
        "candidate_ms": cand,
        "savings_ms": delta,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = matrix()
    leaves = capture_leaf(actual)
    screens = []
    for steps in STEPS:
        try:
            leaf_output = None
            with policy(steps):
                leaf_output = sub.owned_eigh_n320(leaves)
            leaf_finite = bool(torch.isfinite(leaf_output[0]).all() and
                               torch.isfinite(leaf_output[1]).all())
            output = parent(actual, steps)
            checker = list(check_implementation(actual, output))
            ordered = bool((output[1][:, 1:] >= output[1][:, :-1]).all())
            row = {
                "steps": steps,
                "checker": checker,
                "ordered": ordered,
                "leaf_finite": leaf_finite,
                "error": None,
            }
        except Exception as error:
            row = {
                "steps": steps,
                "checker": [False, "exception"],
                "ordered": False,
                "leaf_finite": False,
                "error": repr(error),
            }
        screens.append(row)
        print(json.dumps(row), flush=True)
    passing = [row["steps"] for row in screens
               if row["checker"][0] and row["ordered"] and row["leaf_finite"]]
    chosen = min(passing) if passing else None
    rotations = []
    timing = None
    if chosen is not None:
        for rotation in (3, 5, 17, 42, 123, 5907, 99173, 20260703):
            data = matrix(rotation)
            checker = list(check_implementation(data, parent(data, chosen)))
            rotations.append({"rotation": rotation, "checker": checker})
            print(json.dumps(rotations[-1]), flush=True)
        if all(row["checker"][0] for row in rotations):
            timing = {
                "parent": paired(
                    lambda: parent(actual, None),
                    lambda: parent(actual, chosen),
                    pairs=24,
                ),
            }
            # Time the leaf with small wrappers that correctly close policy.
            def leaf(steps):
                with policy(steps):
                    return sub.owned_eigh_n320(leaves)
            timing["leaf"] = paired(
                lambda: leaf(None), lambda: leaf(chosen), pairs=24
            )
    result = {
        "experiment": "E1389 n320 shortened Sturm plus Rayleigh",
        "submission_sha256": EXPECTED,
        "leaf_shape": list(leaves.shape),
        "screens": screens,
        "chosen": chosen,
        "rotations": rotations,
        "timing": timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"chosen": chosen, "timing": timing}, indent=2), flush=True)


if __name__ == "__main__":
    main()
