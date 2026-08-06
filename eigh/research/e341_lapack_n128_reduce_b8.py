"""B=8 Householder-panel reduction for the LAPACK n128 leaf."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e340_lapack_leaf_steps import solve
from utils import clear_l2_cache


@functools.cache
def reduce_kernel(block: int):
    name = f"e341_lapack_n128_reduce_b{block}"
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            f"constexpr int N=128,TRI=N*(N+1)/2,B={block};",
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, name)
        .replace("__launch_bounds__(768,1)", "__launch_bounds__(256,1)")
        .replace("total=tid<24?scratch[tid]:0.f", "total=tid<8?scratch[tid]:0.f")
        .replace("constexpr int G=4;", "constexpr int G=2;")
        .replace("constexpr int PAIRS=16,ROWS=48;", "constexpr int PAIRS=8,ROWS=32;")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(data, block):
    batch = data.shape[0]
    saved = torch.empty_like(data)
    diagonal = torch.empty(data.shape[:-1], device=data.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    shared = (
        128 * 129 // 2 + 2 * block * 128 + 128 + 32 + 2 * block
    ) * 4
    reduce_kernel(block).launch(
        (batch, 1, 1), (256, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=shared,
    )
    return saved, diagonal, off_diagonal, timers


@torch.no_grad()
def leaf(data, block):
    saved, diagonal, off_diagonal, timers = reduce(data, block)
    vectors, values = solve(diagonal, off_diagonal, timers, 18)
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


def timed(function, repeats=7):
    function(); torch.cuda.synchronize(); samples=[]; output=None
    for _ in range(repeats):
        clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
        begin.record(); output=function(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main():
    matrix = generate_input(
        640, 512, 0, benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    captured = {}
    original = sub._e196_lapack_n128_leaf_eigh
    def capture(data):
        if "leaves" not in captured or data.shape[0] > captured["leaves"].shape[0]:
            captured["leaves"] = data
        return original(data)
    sub._e196_lapack_n128_leaf_eigh = capture
    try: sub.custom_kernel(matrix)
    finally: sub._e196_lapack_n128_leaf_eigh = original
    leaves = captured["leaves"]
    for block in (4, 8):
        median, samples, _ = timed(lambda b=block: reduce(leaves, b), repeats=5)
        print(f"block={block} reduce={median:.4f} samples={samples}", flush=True)
        sub._e196_lapack_n128_leaf_eigh = lambda data,b=block: leaf(data,b)
        try:
            parent, parent_samples, output = timed(
                lambda: sub.custom_kernel(matrix), repeats=7
            )
        finally:
            sub._e196_lapack_n128_leaf_eigh = original
        print(
            f"block={block} parent={parent:.4f} samples={parent_samples} "
            f"check={check_implementation(matrix,output)}", flush=True
        )


if __name__ == "__main__": main()
