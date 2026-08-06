"""WMMA panel-update TRSM variants for rankdef CQR96/128/192."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@functools.cache
def tensor_kernel(n: int):
    name = f"e478_right_trsm{n}_wmma_tf32x1_w4"
    source = (
        sub._E084_TENSOR_TRSM256_SOURCE
        .replace("constexpr int N = 256;", f"constexpr int N = {n};")
        .replace("constexpr int NN = N * N;", "constexpr int NN = N * N;")
        .replace("right_trsm256_wmma_tf32x1_w4", name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def tensor_solve(matrix: torch.Tensor, lower: torch.Tensor):
    n = matrix.shape[-1]
    batch, rows, _ = matrix.shape
    output = torch.empty_like(matrix)
    tensor_kernel(n).launch(
        (batch, (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix, lower, output, batch, rows, n,
            0, 0, rows, n, 0,
        ),
        shared_mem=(n * 32 + 4 * 3 * 256) * 4,
    )
    return output


ORIGINALS = {
    96: sub._rankdef_right_solve96,
    128: sub._rankdef_right_solve128,
    192: sub._rankdef_right_solve192,
}


@contextmanager
def patched(ranks):
    if 96 in ranks:
        sub._rankdef_right_solve96 = tensor_solve
    if 128 in ranks:
        sub._rankdef_right_solve128 = tensor_solve
    if 192 in ranks:
        sub._rankdef_right_solve192 = tensor_solve
    try:
        yield
    finally:
        sub._rankdef_right_solve96 = ORIGINALS[96]
        sub._rankdef_right_solve128 = ORIGINALS[128]
        sub._rankdef_right_solve192 = ORIGINALS[192]


def parent(data, ranks=()):
    with patched(ranks):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    variants = [
        ("production", ()),
        ("tensor192", (192,)),
        ("tensor128", (128,)),
        ("tensor96", (96,)),
        ("tensor_all", (96, 128, 192)),
    ]
    for _, ranks in variants:
        parent(data, ranks)
    torch.cuda.synchronize()
    samples = {name: [] for name, _ in variants}
    for repeat in range(16):
        order = variants if repeat % 2 == 0 else reversed(variants)
        for name, ranks in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            output = parent(data, ranks)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    baseline = statistics.median(samples["production"])
    for name, ranks in variants:
        output = parent(data, ranks)
        check16 = check_implementation(
            data[:16], (output[0][:16], output[1][:16])
        )
        median = statistics.median(samples[name])
        print(
            f"{name} median={median:.6f} speedup={baseline/median:.6f} "
            f"samples={samples[name]} check16={check16}", flush=True,
        )


if __name__ == "__main__":
    main()
