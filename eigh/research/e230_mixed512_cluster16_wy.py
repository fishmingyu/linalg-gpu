"""Combine non-portable cluster16 B32 chase with sparse-WY replay.

Neither isolated change reaches the parent promotion threshold.  This script
tests them as one coherent exact-band asset against the complete actual-seed
mixed512 parent while leaving ``submission.py`` untouched.
"""

from __future__ import annotations

from functools import lru_cache
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import prototype_exact1024 as proto
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@lru_cache(maxsize=1)
def cluster16_kernel():
    name = "research_n512_band32_cluster16"
    source = (
        sub._e214_n512_cluster8_source()
        .replace("__cluster_dims__(8, 1, 1)", "__cluster_dims__(16, 1, 1)")
        .replace(
            "const int batch = blockIdx.x >> 3;",
            "const int batch = blockIdx.x >> 4;",
        )
        .replace("block += 8", "block += 16")
        .replace(sub._E214_N512_CLUSTER8_NAME, name)
    )
    kernel = sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)
    kernel.set_attribute(14, 1)
    return kernel


@torch.no_grad()
def cluster16_reduce(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    cluster16_kernel().launch(
        (matrix.shape[0] * 16, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def sparse_wy(vectors: torch.Tensor, reflectors: torch.Tensor, **_):
    return proto.band32_backtransform_precomputed_wy_n512_tuned(
        vectors,
        reflectors,
        precision_pattern=(True, True, True),
        window=32,
        block_cols=64,
        num_warps=8,
    )


def timed(function, repeats=8, warmup=2):
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    last = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        last = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, last


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, seed, "mixed")
    band = data[sub.mixed_profile_masks(data)["band"]].contiguous()

    base_ms, base_samples, base_reduced = timed(
        lambda: sub._e214_band32_to_tridiagonal_n512(band)
    )
    c16_ms, c16_samples, c16_reduced = timed(
        lambda: cluster16_reduce(band)
    )
    tri_delta = float((base_reduced[0] - c16_reduced[0]).abs().amax())
    print(
        f"band_batch={band.shape[0]} reduce8_ms={base_ms:.6f} "
        f"samples={base_samples}",
        flush=True,
    )
    print(
        f"reduce16_ms={c16_ms:.6f} speedup={base_ms / c16_ms:.3f} "
        f"max_tri_delta={tri_delta:.3g} samples={c16_samples}",
        flush=True,
    )

    original_reduce = sub._e214_band32_to_tridiagonal_n512
    original_back = sub._e095_band32_backtransform
    try:
        baseline_ms, baseline_samples, baseline_output = timed(
            lambda: sub.custom_kernel(data), repeats=6
        )
        baseline_good, baseline_message = check_implementation(
            data, baseline_output
        )
        sub._e214_band32_to_tridiagonal_n512 = cluster16_reduce
        sub._e095_band32_backtransform = sparse_wy
        candidate_ms, candidate_samples, candidate_output = timed(
            lambda: sub.custom_kernel(data), repeats=8
        )
        candidate_good, candidate_message = check_implementation(
            data, candidate_output
        )
    finally:
        sub._e214_band32_to_tridiagonal_n512 = original_reduce
        sub._e095_band32_backtransform = original_back

    print(
        f"baseline_parent_ms={baseline_ms:.6f} samples={baseline_samples} "
        f"correct={baseline_good} {baseline_message}",
        flush=True,
    )
    print(
        f"candidate_parent_ms={candidate_ms:.6f} "
        f"speedup={baseline_ms / candidate_ms:.4f} "
        f"samples={candidate_samples} correct={candidate_good} "
        f"{candidate_message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
