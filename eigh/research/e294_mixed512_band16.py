"""A/B the native B16 band eigensolver against the current B32 route.

The official n=512 ``band`` generator uses half-bandwidth 16.  E287 still
routes those matrices through the common B32 reduction used by dense leaves.
This experiment measures both exact leaves and the complete mixed512 parent
on the evaluator's actual seed (+42 semantics).
"""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def band16_s24(data: torch.Tensor):
    batch, n, _ = data.shape
    reduced = data.clone()
    reflectors = torch.zeros(
        (batch, n, 32, 16), device=data.device, dtype=torch.float32
    )
    sub._band16_reduction_kernel().launch(
        (batch * 8, 1, 1), (256, 1, 1), (reduced, reflectors)
    )
    vectors = torch.empty_like(data)
    values = torch.empty((batch, n), device=data.device, dtype=torch.float32)
    workspace = torch.empty_like(data)
    sub._e187_mixed_tridiag24_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (reduced, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(vectors, values, gap=1.0e-4)
    output = torch.empty_like(data)
    sub._band16_backtransform_kernel(True).launch(
        (batch * 32, 1, 1),
        (256, 1, 1),
        (vectors, output, reflectors),
        shared_mem=sub._BAND16_BACKTRANSFORM_SHARED_BYTES,
    )
    return output, values


def timed(fn, data: torch.Tensor, repeats: int = 8) -> tuple[float, float]:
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
def current_b32(data: torch.Tensor):
    empty = data[:0]
    return sub._mixed512_owned_exact_packed(empty, data, 0)[1]


@torch.no_grad()
def b16_reduce(data: torch.Tensor):
    reduced = data.clone()
    reflectors = torch.empty(
        (data.shape[0], 512, 32, 16), device=data.device, dtype=torch.float32
    )
    sub._band16_reduction_kernel().launch(
        (data.shape[0] * 8, 1, 1),
        (256, 1, 1),
        (reduced, reflectors),
    )
    return reduced, reflectors


@torch.no_grad()
def b16_back(args):
    vectors, reflectors = args
    output = torch.empty_like(vectors)
    sub._band16_backtransform_kernel(True).launch(
        (vectors.shape[0] * 32, 1, 1),
        (256, 1, 1),
        (vectors, output, reflectors),
        shared_mem=sub._BAND16_BACKTRANSFORM_SHARED_BYTES,
    )
    return output


@torch.no_grad()
def full_parent_with_band16(data: torch.Tensor):
    original = sub._mixed512_owned_exact_packed

    def split(dense_exact, band_input, repair_prefix_count):
        dense_output, _ = original(
            dense_exact, band_input[:0], repair_prefix_count
        )
        return dense_output, band16_s24(band_input)

    sub._mixed512_owned_exact_packed = split
    try:
        return sub.custom_kernel(data)
    finally:
        sub._mixed512_owned_exact_packed = original


@torch.no_grad()
def main() -> None:
    seed = benchmark_input_seed(770001)
    mixed = generate_input(640, 512, 2, seed, "mixed")
    masks = sub.mixed_profile_masks(mixed)
    band = mixed[masks["band"]].contiguous()
    print(f"actual_seed={seed} band_count={band.shape[0]}")

    leaves = (
        ("current_b32_s24", current_b32),
        ("native_b16_s30", sub._band16_eigh_512),
        ("native_b16_s24", band16_s24),
    )
    for name, fn in leaves:
        output = fn(band)
        good, message = check_implementation(band, output)
        mean, std = timed(fn, band)
        print(f"{name:20s} {mean:9.4f} +/- {std:7.4f} ms pass={good}")
        print(f"  {message}")

    reduced, reflectors = b16_reduce(band)
    tri_vectors = torch.empty_like(band)
    tri_values = torch.empty((band.shape[0], 512), device=band.device)
    workspace = torch.empty_like(band)
    sub._e187_mixed_tridiag24_kernel().launch(
        (band.shape[0], 1, 1), (512, 1, 1),
        (reduced, tri_vectors, tri_values, workspace),
    )
    phases = (
        ("b16_reduce", b16_reduce, band),
        ("b16_repair", lambda x: sub._band16_repair_twisted512(
            x, tri_values, gap=1.0e-4), tri_vectors),
        ("b16_back", b16_back, (tri_vectors, reflectors)),
    )
    for name, fn, arg in phases:
        mean, std = timed(fn, arg)
        print(f"{name:20s} {mean:9.4f} +/- {std:7.4f} ms")

    parents = (
        ("current_parent", sub.custom_kernel),
        ("b16_s24_parent", full_parent_with_band16),
    )
    for name, fn in parents:
        output = fn(mixed)
        good, message = check_implementation(mixed, output)
        mean, std = timed(fn, mixed, repeats=6)
        print(f"{name:20s} {mean:9.4f} +/- {std:7.4f} ms pass={good}")
        print(f"  {message}")


if __name__ == "__main__":
    main()
