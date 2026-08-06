"""Panel/CTA sweep for the packed n96/n128/n192 Cholesky kernels."""

from __future__ import annotations

from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@lru_cache(maxsize=None)
def kernel(n: int, panel: int):
    name = f"e377_potrf{n}_packed_p{panel}"
    source = (
        sub._N160_PACKED_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", f"constexpr int N = {n};")
        .replace("constexpr int PANEL = 16;", f"constexpr int PANEL = {panel};")
        .replace("potrf160_packed_shared_full_output", name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def factor(gram, n, panel, threads, ridge=1.0e-6):
    output = torch.empty_like(gram)
    kernel(n, panel).launch(
        (gram.shape[0], 1, 1),
        (threads, 1, 1),
        (gram, output, gram.shape[0], ridge),
        shared_mem=(n * (n + 1) // 2 + 1) * 4,
    )
    return output


def timed(fn, repeats=7):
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
            captured.setdefault(_n, matrix)
            return _original(matrix, lower)

        setattr(sub, name, wrapper)
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    for n, original in originals.items():
        setattr(sub, f"_rankdef_right_solve{n}", original)

    current_kernels = {
        96: sub._rankdef_potrf96_kernel,
        128: sub._e095_potrf128_kernel,
        192: sub._rankdef_potrf192_kernel,
    }
    for n in (96, 128, 192):
        matrix = captured[n]
        old = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        gram = matrix.mT @ matrix
        torch.set_float32_matmul_precision(old)
        reference = torch.empty_like(gram)

        def baseline():
            current_kernels[n]().launch(
                (gram.shape[0], 1, 1),
                (256, 1, 1),
                (gram, reference, gram.shape[0], 1.0e-6),
                shared_mem=(n * (n + 1) // 2 + 1) * 4,
            )
            return reference

        base, base_samples = timed(baseline)
        baseline()
        print(
            f"n={n} batch={gram.shape[0]} baseline={base:.6f} "
            f"samples={base_samples}",
            flush=True,
        )
        for panel in (8, 16, 32):
            for threads in (64, 128, 256):
                fn = lambda p=panel, t=threads: factor(gram, n, p, t)
                median, samples = timed(fn)
                output = fn()
                difference = (output - reference).abs().amax().item()
                print(
                    f"  p={panel:2d} t={threads:3d} median={median:.6f} "
                    f"diff={difference:.3g} samples={samples}",
                    flush=True,
                )


if __name__ == "__main__":
    main()

