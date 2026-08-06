"""Use the E214 cluster8 ownership schedule for a true B16 chase."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAME = "e296_band16_n512_cluster8"


@functools.cache
def kernel():
    source = (
        sub._e214_n512_cluster8_source()
        .replace("constexpr int bandwidth = 32;", "constexpr int bandwidth = 16;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace(sub._E214_N512_CLUSTER8_NAME, NAME)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def reduce(data: torch.Tensor):
    output = data.clone()
    # The inherited source keeps storage_band=64.  Pack after the chase so
    # the existing B16 replay can be reused for a complete parent A/B.
    reflectors = torch.empty(
        (data.shape[0], 512, 32, 64), device=data.device, dtype=torch.float32
    )
    kernel().launch(
        (data.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def leaf(data: torch.Tensor):
    reduced, wide_reflectors = reduce(data)
    reflectors = wide_reflectors[..., :16].contiguous()
    vectors = torch.empty_like(data)
    values = torch.empty((data.shape[0], 512), device=data.device)
    workspace = torch.empty_like(data)
    sub._e187_mixed_tridiag24_kernel().launch(
        (data.shape[0], 1, 1),
        (512, 1, 1),
        (reduced, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(vectors, values, gap=1.0e-4)
    output = torch.empty_like(data)
    sub._band16_backtransform_kernel(True).launch(
        (data.shape[0] * 32, 1, 1),
        (256, 1, 1),
        (vectors, output, reflectors),
        shared_mem=sub._BAND16_BACKTRANSFORM_SHARED_BYTES,
    )
    return output, values


def timed(fn, data, repeats=8):
    fn(data)
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn(data)
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.mean(samples), statistics.stdev(samples)


@torch.no_grad()
def main():
    mixed = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = mixed[sub.mixed_profile_masks(mixed)["band"]].contiguous()
    candidates = (
        ("old_b16_reduce", lambda x: (lambda y: y)(sub._band16_eigh_512(x))),
        ("cluster8_b16_reduce", reduce),
        ("current_b32_leaf", lambda x: sub._mixed512_owned_exact_packed(x[:0], x, 0)[1]),
        ("cluster8_b16_leaf", leaf),
    )
    for name, fn in candidates:
        mean, std = timed(fn, band)
        print(f"{name:23s} {mean:9.4f} +/- {std:7.4f} ms")
    output = leaf(band)
    good, message = check_implementation(band, output)
    print(f"leaf pass={good} {message}")


if __name__ == "__main__":
    main()
