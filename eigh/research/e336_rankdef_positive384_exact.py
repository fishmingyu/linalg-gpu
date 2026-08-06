"""Replace rankdef's recursive positive n384 solve by an owned exact leaf."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_rankdef512_perf import build_positive_input
from utils import clear_l2_cache


REDUCE = "e336_band32_to_tri_n384"
SOLVE = "e336_tridiag_twisted384"
REPLAY = "e336_band32_back_n384_w2c4"


@functools.cache
def reduce_kernel():
    source = (
        sub._OWNED_N256_COLUMN_BASE_SOURCE
        .replace("constexpr int n = 512;", "constexpr int n = 384;")
        .replace("constexpr int bandwidth = 63;", "constexpr int bandwidth = 32;")
        .replace("constexpr int max_blocks = 9;", "constexpr int max_blocks = 12;")
        .replace("column_tiled_band_to_tridiagonal_512", REDUCE)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, REDUCE), REDUCE)


@functools.cache
def solve_kernel():
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 384;")
        .replace("tridiag_twisted512", SOLVE)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, SOLVE), SOLVE)


@functools.cache
def replay_kernel():
    source = (
        sub.BACK_SOURCE_352
        .replace("constexpr int N = 352;", "constexpr int N = 384;")
        .replace("constexpr int MAX_BLOCKS = 11;", "constexpr int MAX_BLOCKS = 12;")
        .replace("constexpr int PITCH = 353;", "constexpr int PITCH = 385;")
        .replace("constexpr int COLS = 2;", "constexpr int COLS = 4;")
        .replace("constexpr int CTAS = 176;", "constexpr int CTAS = 96;")
        .replace("for (int wave = 0; wave < 1; ++wave)",
                 "for (int wave = 0; wave < 2; ++wave)")
        .replace("const int local_col = wave * 32 + group;",
                 "const int local_col = wave * 2 + group;")
        .replace(sub.BACK_NAME_352, REPLAY)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, REPLAY), REPLAY)


@torch.no_grad()
def exact384(matrix: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tri = band.clone()
    reflectors = torch.zeros(
        (matrix.shape[0], 384, 12, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    reduce_kernel().launch(
        (matrix.shape[0], 1, 1),
        (1024, 1, 1),
        (tri, reflectors),
    )
    vectors = torch.empty_like(matrix)
    values = torch.empty((matrix.shape[0], 384), device=matrix.device)
    workspace = torch.empty_like(matrix)
    solve_kernel().launch(
        (matrix.shape[0], 1, 1),
        (384, 1, 1),
        (tri, vectors, values, workspace),
    )
    replayed = torch.empty_like(vectors)
    replay_kernel().launch(
        (matrix.shape[0] * 96, 1, 1),
        (64, 1, 1),
        (vectors, replayed, reflectors),
        shared_mem=4 * 385 * 4,
    )
    replayed = sub.dense_panel_backtransform(
        replayed, panels, precision="highest"
    )
    return replayed, values


def timed(function, repeats=5):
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
        640, 512, 0, benchmark_input_seed(770003), "rankdef"
    )
    positive = build_positive_input(matrix)
    for label, function in (
        ("recursive", lambda: sub._rankdef_positive384_fast(positive)),
        ("exact384", lambda: exact384(positive)),
    ):
        median, samples, output = timed(function, repeats=4)
        print(
            f"leaf={label} median={median:.4f} samples={samples} "
            f"check={check_implementation(positive, output)}",
            flush=True,
        )

    original = sub._rankdef_positive384_fast
    try:
        sub._rankdef_positive384_fast = exact384
        median, samples, output = timed(
            lambda: sub.custom_kernel(matrix), repeats=4
        )
    finally:
        sub._rankdef_positive384_fast = original
    print(
        f"parent median={median:.4f} samples={samples} "
        f"check={check_implementation(matrix, output)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
