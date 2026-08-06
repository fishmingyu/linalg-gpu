"""Compact-WY factor/consumer tiling sweep for LAPACK n128 leaves."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch
import triton

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e340_lapack_leaf_steps import reduce, solve
from utils import clear_l2_cache


@torch.no_grad()
def replay(vectors, saved, factor_warps, block_cols, consumer_warps):
    batch, n, _ = vectors.shape
    panel_width = 32
    panel_total = 4
    triangular = torch.empty(
        (batch, panel_total, panel_width, panel_width),
        device=vectors.device,
    )
    sub._householder_compact_t16_kernel[(batch, panel_total)](
        saved, triangular, n, panel_total,
        panel_width=panel_width, block_rows=32,
        num_warps=factor_warps, num_stages=2,
    )
    for panel_id in range(3, -1, -1):
        panel_start = panel_id * 32
        panel_count = min(32, n - 2 - panel_start)
        active_start = panel_start + 1
        panel_rows = n - active_start
        sub._compact_wy_backtransform_kernel[
            (batch, triton.cdiv(n, block_cols))
        ](
            vectors, saved, triangular, n, active_start, panel_rows,
            n * n, panel_start * n + active_start, n, panel_count,
            0, panel_total * 32 * 32, panel_id * 32 * 32,
            panel_width=32, masked_support=True,
            projection_stages=1, block_rows=32,
            block_cols=block_cols, use_tf32=False,
            num_warps=consumer_warps, num_stages=1,
        )
    return vectors


@torch.no_grad()
def leaf(data, steps, config):
    saved, diagonal, off_diagonal, timers = reduce(data)
    vectors, values = solve(diagonal, off_diagonal, timers, steps)
    return replay(vectors, saved, *config), values


ORIGINAL = sub._e196_lapack_n128_leaf_eigh


@contextmanager
def patched(steps, config):
    sub._e196_lapack_n128_leaf_eigh = lambda data: leaf(data, steps, config)
    try:
        yield
    finally:
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL


def parent(data, steps=None, config=None):
    if steps is None:
        return sub.custom_kernel(data)
    with patched(steps, config):
        return sub.custom_kernel(data)


def timed(function, repeats=9):
    function(); torch.cuda.synchronize(); samples=[]
    for _ in range(repeats):
        clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
        begin.record(); output=function(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end)); del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    matrix = generate_input(
        640, 512, 0, benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    captured = {}
    def capture(data):
        if "leaves" not in captured or data.shape[0] > captured["leaves"].shape[0]:
            captured["leaves"] = data
        return ORIGINAL(data)
    sub._e196_lapack_n128_leaf_eigh = capture
    try: sub.custom_kernel(matrix)
    finally: sub._e196_lapack_n128_leaf_eigh = ORIGINAL
    leaves = captured["leaves"]
    saved, diagonal, off_diagonal, timers = reduce(leaves)
    vectors, values = solve(diagonal, off_diagonal, timers, 18)
    configurations = (
        (4, 64, 4),
        (2, 16, 2), (2, 32, 2), (2, 64, 2),
        (4, 32, 4), (4, 128, 8),
        (2, 128, 4), (4, 64, 8),
    )
    reference = replay(vectors.clone(), saved, 4, 64, 4)
    timings = []
    for config in configurations:
        candidate = replay(vectors.clone(), saved, *config)
        difference = (reference - candidate).abs().amax().item()
        median, samples = timed(lambda c=config: replay(vectors.clone(), saved, *c))
        timings.append((median, config))
        print(
            f"replay config={config} median={median:.6f} diff={difference:.8g} "
            f"samples={samples}", flush=True,
        )
    best = min(timings)[1]
    variants = [("production", None, None), ("best18", 18, best), ("best15", 15, best)]
    for _, steps, config in variants: parent(matrix, steps, config)
    samples = {name: [] for name, _, _ in variants}
    for repeat in range(14):
        order = variants if repeat % 2 == 0 else reversed(variants)
        for name, steps, config in order:
            clear_l2_cache(); begin=torch.cuda.Event(True); end=torch.cuda.Event(True)
            begin.record(); output=parent(matrix, steps, config); end.record(); end.synchronize()
            samples[name].append(begin.elapsed_time(end)); del output
    baseline=statistics.median(samples["production"])
    for name, steps, config in variants:
        output=parent(matrix,steps,config); median=statistics.median(samples[name])
        print(
            f"parent {name} config={config} median={median:.6f} "
            f"speedup={baseline/median:.6f} samples={samples[name]} "
            f"check={check_implementation(matrix,output)}", flush=True,
        )


if __name__ == "__main__": main()
