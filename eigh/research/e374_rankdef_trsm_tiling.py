"""Sweep the scalar rankdef TRSM's row tile, panel, and CTA size."""

from __future__ import annotations

from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@lru_cache(maxsize=None)
def kernel(n: int, rows_per_cta: int, panel: int):
    name = f"e374_trsm{n}_p{panel}_r{rows_per_cta}"
    source = (
        sub._N160_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", f"constexpr int N = {n};")
        .replace("right_trsm160_block16_rows32", name)
        .replace("constexpr int ROWS = 32;", f"constexpr int ROWS = {rows_per_cta};")
        .replace("constexpr int PITCH = 33;", f"constexpr int PITCH = {rows_per_cta + 1};")
        .replace("constexpr int PANEL = 16;", f"constexpr int PANEL = {panel};")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def solve(matrix, lower, n, rows_per_cta, panel, threads):
    output = torch.empty_like(matrix)
    rows = matrix.shape[1]
    kernel(n, rows_per_cta, panel).launch(
        (matrix.shape[0], (rows + rows_per_cta - 1) // rows_per_cta, 1),
        (threads, 1, 1),
        (matrix, lower, output, matrix.shape[0], rows),
        shared_mem=n * (rows_per_cta + 1) * 4,
    )
    return output


def timed(fn, repeats=5):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        result = fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del result
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    captured = {}
    originals = {}
    for n in (96, 128, 192):
        name = f"_rankdef_right_solve{n}"
        original = getattr(sub, name)
        originals[n] = original

        def wrapper(matrix, lower, *, _n=n, _original=original):
            captured.setdefault(_n, (matrix, lower))
            return _original(matrix, lower)

        setattr(sub, name, wrapper)
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    for n, original in originals.items():
        setattr(sub, f"_rankdef_right_solve{n}", original)

    for n in (96, 128, 192):
        matrix, lower = captured[n]
        reference = originals[n](matrix, lower)
        base, base_samples = timed(lambda o=originals[n], m=matrix, l=lower: o(m, l))
        print(
            f"n={n} shape={tuple(matrix.shape)} baseline={base:.6f} "
            f"samples={base_samples}",
            flush=True,
        )
        for rows_per_cta in (16, 32, 64):
            for panel in (8, 16, 32):
                if panel > n:
                    continue
                for threads in (128, 256, 512):
                    fn = lambda r=rows_per_cta, p=panel, t=threads: solve(
                        matrix, lower, n, r, p, t
                    )
                    try:
                        median, samples = timed(fn)
                        output = fn()
                        difference = (output - reference).abs().amax().item()
                        print(
                            f"  r={rows_per_cta:2d} p={panel:2d} t={threads:3d} "
                            f"median={median:.6f} diff={difference:.3g} "
                            f"samples={samples}",
                            flush=True,
                        )
                    except Exception as error:
                        print(
                            f"  r={rows_per_cta:2d} p={panel:2d} t={threads:3d} "
                            f"ERROR={error}",
                            flush=True,
                        )


if __name__ == "__main__":
    main()

