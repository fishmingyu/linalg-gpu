"""Phase profile and bisection-step sweep for the LAPACK n128 leaf."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@functools.cache
def solve_kernel(steps: int):
    name = f"e340_lapack_n128_solve_s{steps}"
    source = (
        sub._e196_lapack_n128_solve_source()
        .replace(sub._E196_N128_SOLVE_NAME, name)
        .replace("step < 18", f"step < {steps}")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(data):
    batch = data.shape[0]
    saved = torch.empty_like(data)
    diagonal = torch.empty(data.shape[:-1], device=data.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e196_lapack_n128_reduce_kernel().launch(
        (batch, 1, 1), (256, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E196_N128_REDUCE_SHARED_BYTES,
    )
    return saved, diagonal, off_diagonal, timers


@torch.no_grad()
def solve(diagonal, off_diagonal, timers, steps):
    batch = diagonal.shape[0]
    vectors = torch.empty((batch, 128, 128), device=diagonal.device)
    values = torch.empty_like(diagonal)
    solve_kernel(steps).launch(
        (batch, 1, 1), (256, 1, 1),
        (diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._N128_SHARED_BYTES,
    )
    return vectors, values


@torch.no_grad()
def leaf(data, steps):
    saved, diagonal, off_diagonal, timers = reduce(data)
    vectors, values = solve(diagonal, off_diagonal, timers, steps)
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


def timed(function, repeats=7):
    function()
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main():
    matrix = generate_input(
        640, 512, 0, benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    captured = {}
    original_leaf = sub._e196_lapack_n128_leaf_eigh

    def capture(data):
        if "leaves" not in captured or data.shape[0] > captured["leaves"].shape[0]:
            captured["leaves"] = data
        return original_leaf(data)

    sub._e196_lapack_n128_leaf_eigh = capture
    try:
        sub.custom_kernel(matrix)
    finally:
        sub._e196_lapack_n128_leaf_eigh = original_leaf
    leaves = captured["leaves"]
    saved, diagonal, off_diagonal, timers = reduce(leaves)
    vectors, values = solve(diagonal, off_diagonal, timers, 18)
    phases = (
        ("reduce", lambda: reduce(leaves)),
        ("solve18", lambda: solve(diagonal, off_diagonal, timers, 18)),
        ("replay", lambda: sub._tensor_wy_backtransform_saved_(vectors.clone(), saved)),
        ("leaf18", lambda: leaf(leaves, 18)),
    )
    for label, function in phases:
        median, samples, _ = timed(function, repeats=5)
        print(f"phase={label} median={median:.4f} samples={samples}", flush=True)

    for steps in (14, 13, 12):
        candidate = lambda data, s=steps: leaf(data, s)
        sub._e196_lapack_n128_leaf_eigh = candidate
        try:
            median, samples, output = timed(
                lambda: sub.custom_kernel(matrix), repeats=5
            )
        finally:
            sub._e196_lapack_n128_leaf_eigh = original_leaf
        print(
            f"steps={steps} parent={median:.4f} samples={samples} "
            f"check={check_implementation(matrix, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
