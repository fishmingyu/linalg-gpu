"""E1638: FP64 hierarchical BD&C secular reference on actual band32 data.

This is a mathematical reference, not a performance implementation.  It uses
the positive rank-one decomposition from block divide-and-conquer and merges
32x32 leaves in a balanced tree.  Each rank-one diagonal update is solved by a
vectorized secular bisection.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks


EXPECTED_HASH = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"


def rank_one_secular(
    diagonal: torch.Tensor,
    update: torch.Tensor,
    *,
    iterations: int = 72,
    regularization_relative: float = 1.0e-12,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Eigendecompose a positive rank-one update with gentle deflation lifting.

    The simple Cauchy-vector formula assumes distinct poles and nonzero update
    components.  Rank-deficient profiles violate both assumptions.  A tiny,
    deterministic pole/component lifting makes the nondeflated problem regular
    while perturbing the represented matrix far below the FP32 checker scale.
    An entirely zero update remains an exact no-op.
    """
    batch, n = diagonal.shape
    input_diagonal = diagonal
    scale = diagonal.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
    original_norm2 = update.square().sum(dim=1)
    active = original_norm2 > 1.0e-24 * scale.squeeze(1)

    if regularization_relative:
        gap = regularization_relative * scale
        index = torch.arange(n, device=diagonal.device, dtype=diagonal.dtype)
        diagonal = (
            (diagonal - index[None] * gap).cummax(dim=1).values
            + index[None] * gap
        )
        component_floor = (regularization_relative * scale).sqrt()
        alternating = torch.where(
            (index.to(torch.int64) & 1) == 0,
            torch.ones_like(index),
            -torch.ones_like(index),
        )
        signs = torch.where(update < 0.0, -1.0, 1.0) * alternating[None]
        lifted = signs * component_floor
        update = torch.where(update.abs() < component_floor, lifted, update)
        update = torch.where(active[:, None], update, torch.zeros_like(update))

    positive_inf = torch.full_like(diagonal, math.inf)
    negative_inf = torch.full_like(diagonal, -math.inf)
    lower = torch.nextafter(diagonal, positive_inf)
    upper = torch.empty_like(diagonal)
    upper[:, :-1] = torch.nextafter(diagonal[:, 1:], negative_inf[:, 1:])
    norm2 = update.square().sum(dim=1).clamp_min(torch.finfo(diagonal.dtype).tiny)
    upper[:, -1] = diagonal[:, -1] + norm2 * (1.0 + 8.0 * torch.finfo(diagonal.dtype).eps)

    # Very close poles need an open interval.  The actual band matrices are
    # generic after FP32 reduction, but this guard keeps the reference finite.
    minimum_width = 64.0 * torch.finfo(diagonal.dtype).eps * scale
    collapsed = upper <= lower
    upper = torch.where(collapsed, lower + minimum_width, upper)

    weights = update.square()
    for _ in range(iterations):
        middle = 0.5 * (lower + upper)
        denominator = diagonal[:, :, None] - middle[:, None, :]
        secular = 1.0 + (weights[:, :, None] / denominator).sum(dim=1)
        below = secular < 0.0
        lower = torch.where(below, middle, lower)
        upper = torch.where(below, upper, middle)
    values = 0.5 * (lower + upper)
    vectors = update[:, :, None] / (diagonal[:, :, None] - values[:, None, :])
    vectors /= torch.linalg.vector_norm(vectors, dim=1, keepdim=True).clamp_min(
        torch.finfo(vectors.dtype).tiny
    )
    identity = torch.eye(n, device=diagonal.device, dtype=diagonal.dtype).expand(
        batch, -1, -1
    )
    values = torch.where(active[:, None], values, input_diagonal)
    vectors = torch.where(active[:, None, None], vectors, identity)
    return values, vectors


def rank_one_rational(
    diagonal: torch.Tensor,
    update: torch.Tensor,
    *,
    iterations: int = 6,
    regularization_relative: float = 1.0e-12,
    return_iteration_counts: bool = False,
):
    """Two-pole rational secular iteration inspired by LAPACK xLAED4.

    This deliberately omits xLAED4's uncommon three-pole switch so that the
    fixed GPU schedule stays regular.  Every proposed step is safeguarded by
    the interlacing interval; a Newton step is used if the rational step has
    the wrong sign.
    """
    batch, n = diagonal.shape
    input_diagonal = diagonal
    scale = diagonal.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
    original_norm2 = update.square().sum(dim=1)
    active = original_norm2 > 1.0e-24 * scale.squeeze(1)

    gap = regularization_relative * scale
    index = torch.arange(n, device=diagonal.device, dtype=diagonal.dtype)
    diagonal = (
        (diagonal - index[None] * gap).cummax(dim=1).values
        + index[None] * gap
    )
    component_floor = (regularization_relative * scale).sqrt()
    alternating = torch.where(
        (index.to(torch.int64) & 1) == 0,
        torch.ones_like(index),
        -torch.ones_like(index),
    )
    signs = torch.where(update < 0.0, -1.0, 1.0) * alternating[None]
    update = torch.where(
        update.abs() < component_floor, signs * component_floor, update
    )
    update = torch.where(active[:, None], update, torch.zeros_like(update))
    weights = update.square()

    left_pole = diagonal[:, :-1]
    right_pole = diagonal[:, 1:]
    pole_gap = right_pole - left_pole
    midpoint = 0.5 * (left_pole + right_pole)
    denominator = diagonal[:, :, None] - midpoint[:, None, :]
    full_mid = 1.0 + (weights[:, :, None] / denominator).sum(dim=1)
    left_weight = weights[:, :-1]
    right_weight = weights[:, 1:]
    left_term = left_weight / (left_pole - midpoint)
    right_term = right_weight / (right_pole - midpoint)
    constant = full_mid - left_term - right_term
    origin_left = full_mid > 0.0

    a_left = constant * pole_gap + left_weight + right_weight
    b_left = left_weight * pole_gap
    disc_left = (a_left.square() - 4.0 * b_left * constant).abs().sqrt()
    tau_left = torch.where(
        a_left > 0.0,
        2.0 * b_left / (a_left + disc_left).clamp_min(1.0e-300),
        (a_left - disc_left) / (2.0 * constant),
    )
    a_right = constant * pole_gap - left_weight - right_weight
    b_right = right_weight * pole_gap
    disc_right = (a_right.square() + 4.0 * b_right * constant).abs().sqrt()
    tau_right = torch.where(
        a_right < 0.0,
        2.0 * b_right / (a_right - disc_right).clamp_max(-1.0e-300),
        -(a_right + disc_right) / (2.0 * constant),
    )
    value = torch.where(origin_left, left_pole + tau_left, right_pole + tau_right)
    lower = left_pole.clone()
    upper = right_pole.clone()
    value = value.clamp(
        torch.nextafter(lower, torch.full_like(lower, math.inf)),
        torch.nextafter(upper, torch.full_like(upper, -math.inf)),
    )

    first_converged = torch.zeros_like(value, dtype=torch.int32)
    for iteration in range(iterations):
        delta = diagonal[:, :, None] - value[:, None, :]
        fractions = weights[:, :, None] / delta
        secular = 1.0 + fractions.sum(dim=1)
        derivative = (weights[:, :, None] / delta.square()).sum(dim=1)
        error_scale = 1.0 + fractions.abs().sum(dim=1)
        converged = secular.abs() <= (
            64.0 * torch.finfo(diagonal.dtype).eps * error_scale
        )
        lower = torch.where(secular < 0.0, value, lower)
        upper = torch.where(secular < 0.0, upper, value)

        delta_left = left_pole - value
        delta_right = right_pole - value
        c_left = (
            secular
            - delta_right * derivative
            + pole_gap * left_weight / delta_left.square()
        )
        c_right = (
            secular
            - delta_left * derivative
            - pole_gap * right_weight / delta_right.square()
        )
        coefficient_c = torch.where(origin_left, c_left, c_right)
        coefficient_a = (
            (delta_left + delta_right) * secular
            - delta_left * delta_right * derivative
        )
        coefficient_b = delta_left * delta_right * secular
        discriminant = (
            coefficient_a.square()
            - 4.0 * coefficient_b * coefficient_c
        ).abs().sqrt()
        rational_step = torch.where(
            coefficient_c.abs() < 1.0e-300,
            coefficient_b / coefficient_a,
            torch.where(
                coefficient_a <= 0.0,
                (coefficient_a - discriminant) / (2.0 * coefficient_c),
                2.0 * coefficient_b / (coefficient_a + discriminant),
            ),
        )
        newton_step = -secular / derivative
        converged = converged | (
            newton_step.abs()
            <= 64.0
            * torch.finfo(diagonal.dtype).eps
            * torch.maximum(value.abs(), pole_gap)
        )
        first_converged = torch.where(
            (first_converged == 0) & converged,
            torch.full_like(first_converged, iteration + 1),
            first_converged,
        )
        rational_step = torch.where(
            torch.isfinite(rational_step) & (secular * rational_step < 0.0),
            rational_step,
            newton_step,
        )
        candidate = value + rational_step
        safe = torch.isfinite(candidate) & (candidate > lower) & (candidate < upper)
        next_value = torch.where(safe, candidate, 0.5 * (lower + upper))
        value = torch.where(converged, value, next_value)

    # The last positive-update root has no right pole.  It is one root out of
    # n, so a long scalar bisection is cheap even in the eventual GPU kernel.
    last_left = diagonal[:, -1]
    last_right = last_left + original_norm2 * 1.000000000001
    for _ in range(72):
        middle = 0.5 * (last_left + last_right)
        secular = 1.0 + (weights / (diagonal - middle[:, None])).sum(dim=1)
        last_left = torch.where(secular < 0.0, middle, last_left)
        last_right = torch.where(secular < 0.0, last_right, middle)
    values = torch.cat((value, (0.5 * (last_left + last_right))[:, None]), dim=1)
    vectors = update[:, :, None] / (diagonal[:, :, None] - values[:, None, :])
    vectors /= torch.linalg.vector_norm(vectors, dim=1, keepdim=True).clamp_min(
        torch.finfo(vectors.dtype).tiny
    )
    identity = torch.eye(n, device=diagonal.device, dtype=diagonal.dtype).expand(
        batch, -1, -1
    )
    values = torch.where(active[:, None], values, input_diagonal)
    vectors = torch.where(active[:, None, None], vectors, identity)
    if return_iteration_counts:
        first_converged = torch.where(
            first_converged == 0,
            torch.full_like(first_converged, iterations + 1),
            first_converged,
        )
        first_converged = torch.where(
            active[:, None], first_converged, torch.zeros_like(first_converged)
        )
        return values, vectors, first_converged
    return values, vectors


def block_diagonal(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    batch, nl, _ = left.shape
    nr = right.shape[-1]
    output = torch.zeros(
        (batch, nl + nr, nl + nr), device=left.device, dtype=left.dtype
    )
    output[:, :nl, :nl] = left
    output[:, nl:, nl:] = right
    return output


@torch.no_grad()
def bdc_reference(
    matrix: torch.Tensor,
    block: int = 32,
    relative_svd_threshold: float = 0.0,
    secular_iterations: int = 72,
    secular_method: str = "bisection",
    collect_rational_iterations: bool = False,
    return_top_state: bool = False,
):
    matrix = matrix.double()
    batch, n, _ = matrix.shape
    if n % block or (n // block) & (n // block - 1):
        raise ValueError("reference requires a power-of-two block count")
    count = n // block

    diagonal_blocks = []
    for index in range(count):
        begin = index * block
        diagonal_blocks.append(matrix[:, begin : begin + block, begin : begin + block].clone())

    interface_updates = []
    interface_direction_counts = []
    retained_ranks = []
    reconstruction = torch.zeros_like(matrix)
    for index in range(count - 1):
        left = index * block
        right = (index + 1) * block
        upper = matrix[:, left : left + block, right : right + block]
        # Paper convention uses lower C=U S V.T and upper C.T=V S U.T.
        u, singular, vh = torch.linalg.svd(upper.mT, full_matrices=False)
        if relative_svd_threshold:
            keep = singular >= (
                relative_svd_threshold * singular[:, :1].clamp_min(1.0e-300)
            )
            retained_ranks.append(keep.sum(dim=1))
            singular = torch.where(keep, singular, 0.0)
        else:
            retained_ranks.append((singular > 0.0).sum(dim=1))
        v = vh.mT
        sqrt_singular = singular.clamp_min(0.0).sqrt()
        left_factor = v * sqrt_singular[:, None, :]
        right_factor = u * sqrt_singular[:, None, :]
        diagonal_blocks[index] -= left_factor @ left_factor.mT
        diagonal_blocks[index + 1] -= right_factor @ right_factor.mT
        update = torch.zeros((batch, n, block), device=matrix.device, dtype=matrix.dtype)
        update[:, left : left + block] = left_factor
        update[:, right : right + block] = right_factor
        interface_updates.append(update)
        interface_direction_counts.append(
            int((singular > 0.0).any(dim=0).sum().item())
        )

    for index, diagonal in enumerate(diagonal_blocks):
        begin = index * block
        reconstruction[:, begin : begin + block, begin : begin + block] = diagonal
    for update in interface_updates:
        reconstruction += update @ update.mT
    reconstruction_relative = float(
        (reconstruction - matrix).abs().amax()
        / matrix.abs().amax().clamp_min(1.0e-30)
    )

    components = []
    for index, diagonal in enumerate(diagonal_blocks):
        values, vectors = torch.linalg.eigh(diagonal)
        components.append(
            {
                "start": index,
                "end": index + 1,
                "values": values,
                "vectors": vectors,
            }
        )

    level_reports = []
    rational_histograms = []
    top_state = None
    while len(components) > 1:
        merged = []
        level_worst_orth = 0.0
        for pair in range(0, len(components), 2):
            left = components[pair]
            right = components[pair + 1]
            interface = left["end"] - 1
            direction_count = interface_direction_counts[interface]
            local_start = left["start"] * block
            local_end = right["end"] * block
            update = interface_updates[interface][:, local_start:local_end]

            basis = block_diagonal(left["vectors"], right["vectors"])
            diagonal = torch.cat((left["values"], right["values"]), dim=1)
            order = diagonal.argsort(dim=1)
            diagonal = diagonal.gather(1, order)
            basis = basis.gather(2, order[:, None, :].expand_as(basis))
            transformed = basis.mT @ update
            if return_top_state and len(components) == 2:
                top_state = {
                    "diagonal": diagonal.clone(),
                    "update": transformed[:, :, :direction_count].clone(),
                    "basis": basis.clone(),
                    "direction_count": direction_count,
                }
            accumulated = torch.eye(
                diagonal.shape[1], device=matrix.device, dtype=matrix.dtype
            ).expand(batch, -1, -1).clone()
            for direction in range(direction_count):
                solve_rank_one = (
                    rank_one_rational
                    if secular_method == "rational"
                    else rank_one_secular
                )
                if secular_method == "rational" and collect_rational_iterations:
                    diagonal, rotation, iteration_counts = solve_rank_one(
                        diagonal,
                        transformed[:, :, direction],
                        iterations=secular_iterations,
                        return_iteration_counts=True,
                    )
                    rational_histograms.append(
                        torch.bincount(
                            iteration_counts.flatten(), minlength=secular_iterations + 2
                        )
                    )
                else:
                    diagonal, rotation = solve_rank_one(
                        diagonal,
                        transformed[:, :, direction],
                        iterations=secular_iterations,
                    )
                accumulated = accumulated @ rotation
                if direction + 1 < block:
                    transformed[:, :, direction + 1 :] = (
                        rotation.mT @ transformed[:, :, direction + 1 :]
                    )
            vectors = basis @ accumulated
            identity = torch.eye(
                vectors.shape[-1], device=matrix.device, dtype=matrix.dtype
            )
            orth = (vectors.mT @ vectors - identity).abs().amax()
            level_worst_orth = max(level_worst_orth, float(orth))
            merged.append(
                {
                    "start": left["start"],
                    "end": right["end"],
                    "values": diagonal,
                    "vectors": vectors,
                }
            )
        level_reports.append(
            {
                "component_size": merged[0]["values"].shape[1],
                "component_count": len(merged),
                "worst_elementwise_orthogonality": level_worst_orth,
            }
        )
        components = merged

    result = components[0]
    all_ranks = torch.stack(retained_ranks, dim=1)
    diagnostics = {
        "reconstruction_relative_max": reconstruction_relative,
        "relative_svd_threshold": relative_svd_threshold,
        "secular_iterations": secular_iterations,
        "secular_method": secular_method,
        "retained_rank": {
            "minimum": int(all_ranks.min()),
            "median": float(all_ranks.float().median()),
            "maximum": int(all_ranks.max()),
            "mean": float(all_ranks.float().mean()),
        },
        "levels": level_reports,
    }
    if rational_histograms:
        histogram = torch.stack(rational_histograms).sum(dim=0).cpu().tolist()
        total = sum(histogram[1:])
        diagnostics["rational_iteration_histogram"] = {
            str(index): int(count)
            for index, count in enumerate(histogram)
            if index and count
        }
        diagnostics["rational_iteration_mean"] = (
            sum(index * count for index, count in enumerate(histogram)) / total
        )
        diagnostics["rational_not_converged_at_limit"] = int(
            histogram[secular_iterations + 1]
        )
    output = (result["vectors"].float(), result["values"].float(), diagnostics)
    if return_top_state:
        return (*output, top_state)
    return output


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    _, _, _, band, _ = prepare_band(exact_data)

    tests = {}
    # Cover several actual exact profiles while keeping the FP64 reference
    # small enough for rapid algorithm iteration.
    for name, n, block, threshold, indices in (
        ("n64_b32", 64, 32, 0.0, (0, 1, 5, 20)),
        ("n128_b32_invalid_for_dense_band63", 128, 32, 0.0, (0, 5)),
        ("n128_b64", 128, 64, 0.0, (0, 1, 5, 20)),
        ("n256_b64", 256, 64, 0.0, (0, 20)),
        ("n512_b64", 512, 64, 0.0, (0, 20)),
        ("n1024_b64", 1024, 64, 0.0, (0, 20)),
        ("n1024_b64_trunc_1e2", 1024, 64, 1.0e-2, (0, 20)),
        ("n1024_b64_trunc_3e3", 1024, 64, 3.0e-3, (0, 20)),
        ("n1024_b64_trunc_1e3", 1024, 64, 1.0e-3, (0, 20)),
        ("n1024_b64_trunc_1e4", 1024, 64, 1.0e-4, (0, 20)),
    ):
        sample = band[list(indices), :n, :n].contiguous()
        vectors, values, diagnostics = bdc_reference(
            sample, block=block, relative_svd_threshold=threshold
        )
        checker = list(check_implementation(sample, (vectors, values)))
        tests[name] = {
            "shape": list(sample.shape),
            "block": block,
            "relative_svd_threshold": threshold,
            "indices": list(indices),
            "checker": checker,
            "diagnostics": diagnostics,
        }

    report = {
        "experiment": "E1638 FP64 hierarchical BD&C secular reference",
        "submission_sha256": digest,
        "tests": tests,
    }
    path = ROOT / "results/e1638_bdc_secular_reference.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
