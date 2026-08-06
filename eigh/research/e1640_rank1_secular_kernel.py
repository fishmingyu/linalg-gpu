"""E1640: fixed-schedule rank-one secular root/rotation GPU microbenchmark."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import clear_l2_cache


@triton.jit
def _rank1_secular_bisect_kernel(
    diagonal,
    update,
    output,
    n: tl.constexpr,
    bisection_steps: tl.constexpr,
    newton_steps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    root = tl.program_id(0)
    matrix = tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    base = matrix * n
    poles = tl.load(diagonal + base + offsets, mask=mask, other=0.0)
    vector = tl.load(update + base + offsets, mask=mask, other=0.0)
    weights = vector * vector

    left = tl.load(diagonal + base + root)
    norm2 = tl.sum(tl.where(mask, weights, 0.0), axis=0)
    if root + 1 < n:
        right = tl.load(diagonal + base + root + 1)
    else:
        right = left + norm2 * 1.000001

    # Inputs are deterministically lifted before this kernel.  Keeping the
    # endpoints at the poles maximizes the useful FP32 interval; every tested
    # midpoint is interior unless FP32 bisection has already converged.
    for _ in range(bisection_steps):
        middle = 0.5 * (left + right)
        denominator = poles - middle
        terms = tl.where(mask, weights / denominator, 0.0)
        secular = 1.0 + tl.sum(terms, axis=0)
        left = tl.where(secular < 0.0, middle, left)
        right = tl.where(secular < 0.0, right, middle)

    value = 0.5 * (left + right)
    for _ in range(newton_steps):
        denominator = poles - value
        terms = tl.where(mask, weights / denominator, 0.0)
        secular = 1.0 + tl.sum(terms, axis=0)
        derivative = tl.sum(
            tl.where(mask, weights / (denominator * denominator), 0.0), axis=0
        )
        left = tl.where(secular < 0.0, value, left)
        right = tl.where(secular < 0.0, right, value)
        candidate = value - secular / derivative
        safe = (candidate > left) & (candidate < right)
        value = tl.where(safe, candidate, 0.5 * (left + right))
    tl.store(output + base + root, value)


@triton.jit
def _rank1_cauchy_rotation_kernel(
    diagonal,
    update,
    roots,
    rotation,
    n: tl.constexpr,
    BLOCK: tl.constexpr,
):
    column = tl.program_id(0)
    matrix = tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    vector_base = matrix * n
    pole = tl.load(diagonal + vector_base + offsets, mask=mask, other=0.0)
    update_value = tl.load(update + vector_base + offsets, mask=mask, other=0.0)
    root = tl.load(roots + vector_base + column)
    value = tl.where(mask, update_value / (pole - root), 0.0)
    inverse_norm = tl.rsqrt(tl.sum(value * value, axis=0))
    output_base = matrix * n * n + offsets * n + column
    tl.store(rotation + output_base, value * inverse_norm, mask=mask)


@triton.jit
def _rank1_secular_rational_kernel(
    diagonal,
    update,
    output,
    iteration_output,
    tau_output,
    origin_output,
    n: tl.constexpr,
    max_steps: tl.constexpr,
    epsilon: tl.constexpr,
    BLOCK: tl.constexpr,
):
    root = tl.program_id(0)
    matrix = tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    base = matrix * n
    poles = tl.load(diagonal + base + offsets, mask=mask, other=0.0)
    vector = tl.load(update + base + offsets, mask=mask, other=0.0)
    weights = vector * vector
    left_pole = tl.load(diagonal + base + root)
    norm2 = tl.sum(tl.where(mask, weights, 0.0), axis=0)

    if root + 1 == n:
        origin = left_pole
        lower = 0.0
        upper = norm2 * 1.000001
        for _ in range(40):
            middle = 0.5 * (lower + upper)
            denominator = (poles - origin) - middle
            secular = 1.0 + tl.sum(
                tl.where(mask, weights / denominator, 0.0), axis=0
            )
            lower = tl.where(secular < 0.0, middle, lower)
            upper = tl.where(secular < 0.0, upper, middle)
        tau = 0.5 * (lower + upper)
        value = origin + tau
        origin_index = root
        iterations = 40
    else:
        right_pole = tl.load(diagonal + base + root + 1)
        pole_gap = right_pole - left_pole
        midpoint = 0.5 * (left_pole + right_pole)
        denominator = poles - midpoint
        fractions = tl.where(mask, weights / denominator, 0.0)
        full_mid = 1.0 + tl.sum(fractions, axis=0)
        left_weight = tl.load(update + base + root)
        left_weight *= left_weight
        right_weight = tl.load(update + base + root + 1)
        right_weight *= right_weight
        constant = (
            full_mid
            - left_weight / (left_pole - midpoint)
            - right_weight / (right_pole - midpoint)
        )
        origin_left = full_mid > 0.0

        coefficient_a = constant * pole_gap + left_weight + right_weight
        coefficient_b = left_weight * pole_gap
        discriminant = tl.sqrt(
            tl.abs(coefficient_a * coefficient_a - 4.0 * coefficient_b * constant)
        )
        tau_left = tl.where(
            coefficient_a > 0.0,
            2.0 * coefficient_b / (coefficient_a + discriminant),
            (coefficient_a - discriminant) / (2.0 * constant),
        )
        coefficient_a_right = constant * pole_gap - left_weight - right_weight
        coefficient_b_right = right_weight * pole_gap
        discriminant_right = tl.sqrt(
            tl.abs(
                coefficient_a_right * coefficient_a_right
                + 4.0 * coefficient_b_right * constant
            )
        )
        tau_right = tl.where(
            coefficient_a_right < 0.0,
            2.0
            * coefficient_b_right
            / (coefficient_a_right - discriminant_right),
            -(coefficient_a_right + discriminant_right) / (2.0 * constant),
        )
        origin = tl.where(origin_left, left_pole, right_pole)
        origin_index = tl.where(origin_left, root, root + 1)
        tau = tl.where(origin_left, tau_left, tau_right)
        lower = left_pole - origin
        upper = right_pole - origin
        tau = tl.maximum(lower, tl.minimum(upper, tau))

        iterations = 0
        converged = False
        while (iterations < max_steps) & (~converged):
            delta = (poles - origin) - tau
            fractions = tl.where(mask, weights / delta, 0.0)
            secular = 1.0 + tl.sum(fractions, axis=0)
            derivative = tl.sum(
                tl.where(mask, weights / (delta * delta), 0.0), axis=0
            )
            error_scale = 1.0 + tl.sum(tl.abs(fractions), axis=0)
            newton_step = -secular / derivative
            converged = (tl.abs(secular) <= 64.0 * epsilon * error_scale) | (
                tl.abs(newton_step)
                <= 64.0
                * epsilon
                * tl.maximum(tl.abs(origin + tau), pole_gap)
            )
            lower = tl.where(secular < 0.0, tau, lower)
            upper = tl.where(secular < 0.0, upper, tau)

            delta_left = (left_pole - origin) - tau
            delta_right = (right_pole - origin) - tau
            coefficient_c_left = (
                secular
                - delta_right * derivative
                + pole_gap * left_weight / (delta_left * delta_left)
            )
            coefficient_c_right = (
                secular
                - delta_left * derivative
                - pole_gap * right_weight / (delta_right * delta_right)
            )
            coefficient_c = tl.where(
                origin_left, coefficient_c_left, coefficient_c_right
            )
            coefficient_a = (
                (delta_left + delta_right) * secular
                - delta_left * delta_right * derivative
            )
            coefficient_b = delta_left * delta_right * secular
            discriminant = tl.sqrt(
                tl.abs(
                    coefficient_a * coefficient_a
                    - 4.0 * coefficient_b * coefficient_c
                )
            )
            rational_step = tl.where(
                coefficient_a <= 0.0,
                (coefficient_a - discriminant) / (2.0 * coefficient_c),
                2.0 * coefficient_b / (coefficient_a + discriminant),
            )
            rational_step = tl.where(
                (secular * rational_step < 0.0) & (rational_step == rational_step),
                rational_step,
                newton_step,
            )
            candidate = tau + rational_step
            safe = (
                (candidate == candidate) & (candidate > lower) & (candidate < upper)
            )
            next_value = tl.where(safe, candidate, 0.5 * (lower + upper))
            tau = tl.where(converged, tau, next_value)
            iterations += 1
        value = origin + tau

    tl.store(output + base + root, value)
    tl.store(iteration_output + base + root, iterations)
    tl.store(tau_output + base + root, tau)
    tl.store(origin_output + base + root, origin_index)


@triton.jit
def _stable_delta_kernel(
    diagonal,
    tau,
    origin_index,
    delta,
    n: tl.constexpr,
    BLOCK: tl.constexpr,
):
    column = tl.program_id(0)
    matrix = tl.program_id(1)
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    base = matrix * n
    origin = tl.load(origin_index + base + column)
    origin_pole = tl.load(diagonal + base + origin)
    shift = tl.load(tau + base + column)
    poles = tl.load(diagonal + base + offsets, mask=mask, other=0.0)
    values = (poles - origin_pole) - shift
    output = matrix * n * n + offsets * n + column
    tl.store(delta + output, values, mask=mask)


@triton.jit
def _corrected_weight_kernel(
    diagonal,
    original_update,
    delta,
    corrected,
    n: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    matrix = tl.program_id(1)
    columns = tl.arange(0, BLOCK)
    mask = columns < n
    vector_base = matrix * n
    pole = tl.load(diagonal + vector_base + row)
    other_poles = tl.load(
        diagonal + vector_base + columns, mask=mask, other=0.0
    )
    delta_row = tl.load(
        delta + matrix * n * n + row * n + columns, mask=mask, other=1.0
    )
    ratio = tl.where(
        mask & (columns != row), delta_row / (pole - other_poles), 1.0
    )
    diagonal_delta = tl.load(delta + matrix * n * n + row * n + row)
    tiny = 1.0e-30
    log_magnitude = tl.log(tl.maximum(tl.abs(diagonal_delta), tiny)) + tl.sum(
        tl.log(tl.maximum(tl.abs(ratio), tiny)), axis=0
    )
    sign_source = tl.load(original_update + vector_base + row)
    sign = tl.where(sign_source < 0.0, -1.0, 1.0)
    tl.store(corrected + vector_base + row, sign * tl.exp(0.5 * log_magnitude))


@triton.jit
def _stable_rotation_kernel(
    corrected,
    delta,
    rotation,
    n: tl.constexpr,
    BLOCK: tl.constexpr,
):
    column = tl.program_id(0)
    matrix = tl.program_id(1)
    rows = tl.arange(0, BLOCK)
    mask = rows < n
    vector_base = matrix * n
    weight = tl.load(corrected + vector_base + rows, mask=mask, other=0.0)
    denominator = tl.load(
        delta + matrix * n * n + rows * n + column, mask=mask, other=1.0
    )
    value = tl.where(mask, weight / denominator, 0.0)
    value *= tl.rsqrt(tl.sum(value * value, axis=0))
    tl.store(
        rotation + matrix * n * n + rows * n + column, value, mask=mask
    )


def secular_bisect(
    diagonal: torch.Tensor,
    update: torch.Tensor,
    bisection_steps: int,
    newton_steps: int = 0,
):
    batch, n = diagonal.shape
    output = torch.empty_like(diagonal)
    block = triton.next_power_of_2(n)
    _rank1_secular_bisect_kernel[(n, batch)](
        diagonal,
        update,
        output,
        n=n,
        bisection_steps=bisection_steps,
        newton_steps=newton_steps,
        BLOCK=block,
        num_warps=8,
    )
    return output


def cauchy_rotation(diagonal, update, roots):
    batch, n = diagonal.shape
    output = torch.empty((batch, n, n), device=diagonal.device, dtype=diagonal.dtype)
    block = triton.next_power_of_2(n)
    _rank1_cauchy_rotation_kernel[(n, batch)](
        diagonal,
        update,
        roots,
        output,
        n=n,
        BLOCK=block,
        num_warps=8,
    )
    return output


def secular_rational(diagonal, update, max_steps=12, return_stable=False):
    batch, n = diagonal.shape
    output = torch.empty_like(diagonal)
    iteration_output = torch.empty_like(diagonal, dtype=torch.int32)
    tau_output = torch.empty_like(diagonal)
    origin_output = torch.empty_like(diagonal, dtype=torch.int32)
    block = triton.next_power_of_2(n)
    epsilon = torch.finfo(diagonal.dtype).eps
    _rank1_secular_rational_kernel[(n, batch)](
        diagonal,
        update,
        output,
        iteration_output,
        tau_output,
        origin_output,
        n=n,
        max_steps=max_steps,
        epsilon=epsilon,
        BLOCK=block,
        num_warps=8,
    )
    if return_stable:
        return output, iteration_output, tau_output, origin_output
    return output, iteration_output


def stable_cauchy_rotation(diagonal, update, tau, origin):
    batch, n = diagonal.shape
    block = triton.next_power_of_2(n)
    delta = torch.empty((batch, n, n), device=diagonal.device, dtype=diagonal.dtype)
    corrected = torch.empty_like(diagonal)
    rotation = torch.empty_like(delta)
    _stable_delta_kernel[(n, batch)](
        diagonal, tau, origin, delta, n=n, BLOCK=block, num_warps=8
    )
    _corrected_weight_kernel[(n, batch)](
        diagonal,
        update,
        delta,
        corrected,
        n=n,
        BLOCK=block,
        num_warps=8,
    )
    _stable_rotation_kernel[(n, batch)](
        corrected, delta, rotation, n=n, BLOCK=block, num_warps=8
    )
    return rotation


def timed(function, repeats=9):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    torch.manual_seed(1640)
    reports = {}
    for n, nodes in ((128, 31 * 8), (256, 31 * 4), (512, 31 * 2), (1024, 31)):
        # Smooth but nonuniform poles approximate intermediate merge spectra.
        diagonal = torch.randn((nodes, n), device="cuda", dtype=torch.float32)
        diagonal = diagonal.sort(dim=1).values
        index = torch.arange(n, device="cuda", dtype=torch.float32)
        minimum_gap = 2.0e-6
        diagonal = (
            diagonal - index[None] * minimum_gap
        ).cummax(dim=1).values + index[None] * minimum_gap
        update = 0.03 * torch.randn_like(diagonal)

        stage = {}
        for bisection_steps, newton_steps in (
            (8, 0),
            (12, 0),
            (16, 0),
            (4, 2),
            (4, 4),
            (4, 6),
            (2, 6),
        ):
            name = f"roots_b{bisection_steps}_n{newton_steps}"
            roots = secular_bisect(
                diagonal, update, bisection_steps, newton_steps
            )
            stage[name] = timed(
                lambda b=bisection_steps, q=newton_steps: secular_bisect(
                    diagonal, update, b, q
                )
            )
            if n == 128:
                oracle = torch.linalg.eigvalsh(
                    torch.diag_embed(diagonal[:2].double())
                    + update[:2, :, None].double() * update[:2, None, :].double()
                ).float()
                error = (roots[:2] - oracle).abs()
                stage[name]["oracle_max_abs"] = float(error.max())
                stage[name]["oracle_scaled_max"] = float(
                    error.max() / oracle.abs().amax().clamp_min(1.0e-30)
                )

        roots = secular_bisect(diagonal, update, 4, 4)
        stage["cauchy_rotation"] = timed(
            lambda: cauchy_rotation(diagonal, update, roots)
        )
        rational_roots, rational_iterations, rational_tau, rational_origin = secular_rational(
            diagonal, update, max_steps=12, return_stable=True
        )
        stage["rational_dynamic12"] = timed(
            lambda: secular_rational(diagonal, update, max_steps=12)
        )
        stage["stable_cauchy_rotation"] = timed(
            lambda: stable_cauchy_rotation(
                diagonal, update, rational_tau, rational_origin
            )
        )
        stage["rational_dynamic12"]["iteration_histogram"] = {
            str(index): int(count)
            for index, count in enumerate(
                torch.bincount(rational_iterations.flatten()).cpu().tolist()
            )
            if count
        }
        if n == 128:
            error = (rational_roots[:2] - oracle).abs()
            stage["rational_dynamic12"]["oracle_max_abs"] = float(error.max())
            rotation = stable_cauchy_rotation(
                diagonal[:2],
                update[:2],
                rational_tau[:2],
                rational_origin[:2],
            )
            identity = torch.eye(n, device="cuda", dtype=rotation.dtype)
            stage["rational_dynamic12"]["rotation_orthogonality"] = float(
                (rotation.mT @ rotation - identity).abs().amax()
            )
        reports[f"n{n}_nodes{nodes}"] = stage

    report = {
        "experiment": "E1640 rank-one secular Triton microbenchmark",
        "device": torch.cuda.get_device_name(),
        "levels": reports,
    }
    path = ROOT / "results/e1640_rank1_secular_kernel.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
