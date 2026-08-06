"""Evaluate compact-WY replay for the native-band mixed512 subgroup.

This is deliberately research-only: production ``submission.py`` remains the
fully gated E220 checkpoint until both numerical and complete-parent gates pass.
"""

from __future__ import annotations

import argparse
import math

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import prototype_exact1024 as proto


@torch.no_grad()
def timed(callable_, repeats: int = 10) -> tuple[float, object]:
    result = callable_()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = callable_()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    samples.sort()
    return samples[len(samples) // 2], result


@torch.no_grad()
def highest_newton(
    vectors: torch.Tensor,
    matrix: torch.Tensor,
    *,
    rayleigh: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = vectors.mT @ vectors
    eye = torch.eye(512, device=vectors.device).expand(vectors.shape[0], -1, -1)
    vectors = 0.5 * vectors @ (3.0 * eye - gram)
    values = None
    if rayleigh:
        aq = matrix @ vectors
        values = (vectors * aq).sum(dim=1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, 512, -1))
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def first_order_refine(
    matrix: torch.Tensor,
    vectors: torch.Tensor,
    *,
    cap: float = 5.0e-3,
    relative_gap_floor: float = 1.0e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One global Rayleigh-basis Jacobi correction followed by polar Newton."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    projected = vectors.mT @ (matrix @ vectors)
    values = projected.diagonal(dim1=-2, dim2=-1)
    span = (values[:, -1] - values[:, 0]).abs().clamp_min(1.0e-30)
    difference = values[:, :, None] - values[:, None, :]
    valid = difference.abs() > relative_gap_floor * span[:, None, None]
    correction = torch.where(
        valid,
        -projected / difference,
        torch.zeros_like(projected),
    ).clamp(-cap, cap)
    correction = 0.5 * (correction - correction.mT)
    vectors = vectors + vectors @ correction
    vectors, values = highest_newton(vectors, matrix, rayleigh=True)
    torch.set_float32_matmul_precision(previous)
    assert values is not None
    return vectors, values


@torch.no_grad()
def prepare(seed: int):
    data = generate_input(
        640, 512, 2, benchmark_input_seed(seed), "mixed"
    )
    mask = sub.mixed_profile_masks(data)["band"]
    band = data[mask].contiguous()
    tridiagonal, reflectors = sub._e214_band32_to_tridiagonal_n512(band)
    vectors = torch.empty_like(band)
    values = torch.empty((band.shape[0], 512), device=band.device)
    workspace = torch.empty_like(band)
    sub._e187_mixed_tridiag24_kernel().launch(
        (band.shape[0], 1, 1),
        (512, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    vectors = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    torch.cuda.synchronize()
    return band, vectors, values, reflectors


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=770001)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    matrix, tridiagonal_vectors, values, reflectors = prepare(args.seed)
    print(
        f"declared_seed={args.seed} actual_seed={benchmark_input_seed(args.seed)} "
        f"band_batch={matrix.shape[0]}"
    )

    baseline_ms, baseline_vectors = timed(
        lambda: sub._e095_band32_backtransform(
            tridiagonal_vectors, reflectors
        ),
        args.repeats,
    )
    print(
        f"baseline_replay_ms={baseline_ms:.6f} "
        f"check={check_implementation(matrix, (baseline_vectors, values))}"
    )

    for pattern in (
        (False, False, False),
        (True, False, True),
        (True, True, True),
    ):
        replay = lambda: proto.band32_backtransform_precomputed_wy_n512(
            tridiagonal_vectors, reflectors, precision_pattern=pattern
        )
        replay_ms, candidate = timed(replay, args.repeats)
        direct_check = check_implementation(matrix, (candidate, values))
        polish_ms, polished = timed(
            lambda: highest_newton(replay(), matrix),
            args.repeats,
        )
        polished_vectors, polished_values = polished
        polished_check = check_implementation(
            matrix, (polished_vectors, polished_values)
        )
        refine_ms, refined = timed(
            lambda: first_order_refine(matrix, replay()),
            args.repeats,
        )
        refined_check = check_implementation(matrix, refined)
        print(
            f"pattern={pattern} replay_ms={replay_ms:.6f} "
            f"direct={direct_check} polish_total_ms={polish_ms:.6f} "
            f"polished={polished_check} refine_total_ms={refine_ms:.6f} "
            f"refined={refined_check}"
        )


if __name__ == "__main__":
    main()
