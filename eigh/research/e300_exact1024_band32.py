"""First complete n1024 dense->B32->tridiagonal owned exact prototype."""

from __future__ import annotations

import functools
import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


TRI_NAME = "e300_tridiag_twisted1024_s24"
BACK_NAME = "e300_band32_backtransform_n1024_c4"


@functools.cache
def tri_kernel(steps: int = 24):
    name = f"e300_tridiag_twisted1024_s{steps}"
    source = (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", "__launch_bounds__(1024, 1)")
        .replace("for (int step = 0; step < 30; ++step)",
                 f"for (int step = 0; step < {steps}; ++step)")
        .replace("tridiag_twisted512", name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.cache
def back_kernel():
    source = (
        sub._e095_band32_back_source()
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("constexpr int MAX_BLOCKS = 16;", "constexpr int MAX_BLOCKS = 32;")
        .replace("constexpr int PITCH = 513;", "constexpr int PITCH = 1025;")
        .replace("constexpr int CTAS = 256;", "constexpr int CTAS = 512;")
        .replace(sub._E095_B32_BACK_NAME, BACK_NAME)
    )
    source = sub._pipeline_band_back_source(
        source, prefetch_reflector=False, xor_reduce=True
    )
    source = (
        source.replace("constexpr int COLS = 2;", "constexpr int COLS = 4;")
        .replace("constexpr int CTAS = 512;", "constexpr int CTAS = 256;")
        .replace("for (int wave = 0; wave < 1; ++wave)",
                 "for (int wave = 0; wave < 2; ++wave)")
        .replace("const int local_col = group;",
                 "const int local_col = wave * 2 + group;")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, BACK_NAME), BACK_NAME)


@torch.no_grad()
def tridiag_solve(matrix: torch.Tensor, steps: int = 24):
    vectors = torch.empty_like(matrix)
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    workspace = torch.empty_like(matrix)
    tri_kernel(steps).launch(
        (matrix.shape[0], 1, 1),
        (1024, 1, 1),
        (matrix, vectors, values, workspace),
    )
    return vectors, values


@torch.no_grad()
def band_back(vectors: torch.Tensor, reflectors: torch.Tensor):
    output = torch.empty_like(vectors)
    back_kernel().launch(
        (vectors.shape[0] * 256, 1, 1),
        (64, 1, 1),
        (vectors, output, reflectors),
        shared_mem=4 * 1025 * 4,
    )
    return output


@torch.no_grad()
def exact(matrix: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    vectors, values = tridiag_solve(tridiagonal)
    vectors = band_back(vectors, reflectors)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


def timed(fn, repeats=5):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del result
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    mask = ~(dense | repeated)
    matrix = data[mask].contiguous()
    exact_labels = labels[mask]

    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    tri_vectors, tri_values = tridiag_solve(tridiagonal)
    phases = (
        ("dense_to_band", lambda: sub.dense_to_band32(
            matrix, precision="tf32x3", save_panels=True)),
        ("band_to_tri", lambda: reduce(band)),
        ("tri_solve", lambda: tridiag_solve(tridiagonal)),
        ("band_back", lambda: band_back(tri_vectors, reflectors)),
        ("dense_back", lambda: sub.dense_panel_backtransform(
            tri_vectors.clone(), panels, precision="highest")),
        ("complete", lambda: exact(matrix)),
    )
    for name, fn in phases:
        median, samples = timed(fn)
        print(f"{name:14s} median={median:.4f} samples={samples}")

    output = exact(matrix)
    good, message = check_implementation(matrix, output)
    print(f"check={good} {message}")
    q, values = output
    residual = (matrix @ q - q * values[:, None, :]).abs().sum(1).amax(1)
    scale = matrix.abs().sum(1).amax(1).clamp_min(1.0e-30)
    scaled = residual / (torch.finfo(torch.float32).eps * 1024 * scale)
    for index, profile in enumerate(ref._MIXED_PROFILES):
        group = exact_labels == index
        if bool(group.any()):
            print(
                f"profile={profile:10s} count={int(group.sum())} "
                f"scaled_eigen_max={float(scaled[group].amax()):.4g}"
            )


if __name__ == "__main__":
    main()
