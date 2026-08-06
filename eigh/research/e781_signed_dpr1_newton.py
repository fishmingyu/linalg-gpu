"""E781 mathematical feasibility of sequential signed DPR1 updates.

The 64x64 coupling [[0,I],[I,0]] is diagonalized into 32 positive and 32
negative rank-one updates.  Every DPR1 level uses a pole-aware two-pole
rational interpolation, with safeguarded Newton and bisection fallbacks.
This is a correctness screen, not a production implementation.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation
from research.e757_block_secular_cluster_repair import setup


EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
OUTPUT = ROOT / "results/e781_signed_dpr1_newton.json"
ITERATIONS = (4, 6, 8, 10)
MATRICES = (0,)
N = 1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def secular_terms(diagonal, weight_square, rho, shifts):
    denominator = diagonal[:, None] - shifts[None, :]
    terms = weight_square[:, None] / denominator
    function = 1.0 + rho * terms.sum(dim=0)
    derivative = rho * (
        weight_square[:, None] / denominator.square()
    ).sum(dim=0)
    scale = 1.0 + terms.abs().sum(dim=0)
    return function, derivative, scale, denominator


def brackets(diagonal, weight_square, rho):
    update_norm_square = weight_square.sum()
    span = max(float(diagonal[-1] - diagonal[0]), 1.0)
    guard = 8.0 * torch.finfo(torch.float64).eps * span
    if rho > 0.0:
        lower = diagonal.clone()
        upper = torch.cat((
            diagonal[1:],
            (diagonal[-1] + update_norm_square + guard)[None],
        ))
        left_weight = weight_square
        right_weight = torch.cat((
            weight_square[1:], weight_square.new_zeros(1)
        ))
        interior = torch.arange(N, device=diagonal.device) < N - 1
    else:
        lower = torch.cat((
            (diagonal[0] - update_norm_square - guard)[None],
            diagonal[:-1],
        ))
        upper = diagonal.clone()
        left_weight = torch.cat((
            weight_square.new_zeros(1), weight_square[:-1]
        ))
        right_weight = weight_square
        interior = torch.arange(N, device=diagonal.device) > 0
    return lower, upper, left_weight, right_weight, interior


def rational_candidate(
    x, function, derivative, rho, fixed_lower, fixed_upper,
    left_weight, right_weight, interior, active_lower, active_upper,
):
    # Approximate all non-adjacent poles by a constant and solve the remaining
    # two-pole secular equation exactly in t=x-fixed_lower.
    left_denominator = fixed_lower - x
    right_denominator = fixed_upper - x
    dominant = rho * (
        left_weight / left_denominator
        + right_weight / right_denominator
    )
    constant = function - dominant
    width = fixed_upper - fixed_lower
    coefficient_a = constant
    coefficient_b = (
        -constant * width - rho * (left_weight + right_weight)
    )
    coefficient_c = rho * left_weight * width
    discriminant = (
        coefficient_b.square()
        - 4.0 * coefficient_a * coefficient_c
    ).clamp_min(0.0)
    square_root = discriminant.sqrt()
    signed_root = torch.where(
        coefficient_b >= 0.0, square_root, -square_root
    )
    stable_q = -0.5 * (coefficient_b + signed_root)
    tiny = torch.finfo(torch.float64).tiny
    first_t = stable_q / torch.where(
        coefficient_a.abs() > tiny, coefficient_a,
        torch.ones_like(coefficient_a),
    )
    second_t = coefficient_c / torch.where(
        stable_q.abs() > tiny, stable_q, torch.ones_like(stable_q)
    )
    first = fixed_lower + first_t
    second = fixed_lower + second_t
    newton = x - function / derivative
    first_valid = (
        interior & torch.isfinite(first)
        & (first > active_lower) & (first < active_upper)
    )
    second_valid = (
        interior & torch.isfinite(second)
        & (second > active_lower) & (second < active_upper)
    )
    choose_first = first_valid & (
        ~second_valid | ((first - newton).abs() <= (second - newton).abs())
    )
    rational = torch.where(choose_first, first, second)
    rational_valid = first_valid | second_valid

    # The two exterior roots have one adjacent pole.  A constant remainder
    # gives a one-pole rational interpolation.
    if rho > 0.0:
        edge = N - 1
        edge_constant = function[edge] - rho * (
            left_weight[edge] / left_denominator[edge]
        )
        edge_t = rho * left_weight[edge] / edge_constant
        edge_value = fixed_lower[edge] + edge_t
    else:
        edge = 0
        edge_constant = function[edge] - rho * (
            right_weight[edge] / right_denominator[edge]
        )
        edge_t = -rho * right_weight[edge] / edge_constant
        edge_value = fixed_upper[edge] - edge_t
    edge_valid = (
        torch.isfinite(edge_value)
        & (edge_value > active_lower[edge])
        & (edge_value < active_upper[edge])
    )
    rational[edge] = edge_value
    rational_valid[edge] = edge_valid

    newton_valid = (
        torch.isfinite(newton)
        & (newton > active_lower) & (newton < active_upper)
    )
    midpoint = 0.5 * (active_lower + active_upper)
    # Once Newton is bracket-safe it has true local quadratic convergence.
    # The two-pole rational model is the globalization fallback, followed by
    # bisection.  Preferring the rational model locally degrades to a merely
    # linear fixed-point iteration on this workload.
    candidate = torch.where(
        newton_valid, newton,
        torch.where(rational_valid, rational, midpoint),
    )
    return candidate, rational_valid, newton_valid


def dpr1(diagonal, update, rho, iterations):
    weight_square = update.square()
    lower, upper, left_weight, right_weight, interior = brackets(
        diagonal, weight_square, rho
    )
    fixed_lower = lower.clone()
    fixed_upper = upper.clone()
    x = 0.5 * (lower + upper)
    rational_uses = 0
    newton_uses = 0
    bisection_uses = 0
    max_iteration_residual = []
    converged = torch.zeros(N, device=diagonal.device, dtype=torch.bool)
    for _ in range(iterations):
        function, derivative, scale, _ = secular_terms(
            diagonal, weight_square, rho, x
        )
        relative = function.abs() / scale
        max_iteration_residual.append(float(relative.max()))
        newly_converged = relative < 2.0e-14
        move_lower = rho * function < 0.0
        active = ~(converged | newly_converged)
        lower = torch.where(active & move_lower, x, lower)
        upper = torch.where(active & ~move_lower, x, upper)
        candidate, rational_valid, newton_valid = rational_candidate(
            x, function, derivative, rho, fixed_lower, fixed_upper,
            left_weight, right_weight, interior, lower, upper,
        )
        rational_uses += int((active & ~newton_valid & rational_valid).sum())
        newton_uses += int((active & newton_valid).sum())
        bisection_uses += int(
            (active & ~rational_valid & ~newton_valid).sum()
        )
        x = torch.where(active, candidate, x)
        converged |= newly_converged

    function, derivative, scale, denominator = secular_terms(
        diagonal, weight_square, rho, x
    )
    relative_residual = function.abs() / scale
    out_of_bracket = ~(
        torch.isfinite(x) & (x > fixed_lower) & (x < fixed_upper)
    )
    spectral = update[:, None] / denominator
    norm = spectral.square().sum(dim=0).sqrt()
    vectors = spectral / norm[None, :]
    identity = torch.eye(N, device=diagonal.device, dtype=torch.float64)
    gram = vectors.mT @ vectors
    local_matrix_vectors = (
        diagonal[:, None] * vectors
        + rho * update[:, None] * (update @ vectors)[None, :]
    )
    local_residual = (
        local_matrix_vectors - vectors * x[None, :]
    ).norm(dim=0)
    local_scale = (
        diagonal.abs().amax() + update.norm().square() + x.abs()
    ).clamp_min(1.0)
    span = max(float(diagonal[-1] - diagonal[0]), 1.0)
    deflation_threshold = (
        32.0 * torch.finfo(torch.float64).eps
        * max(float(update.norm()), 1.0)
    )
    metrics = {
        "max_iteration_relative_residual": max_iteration_residual,
        "final_max_relative_secular_residual": float(relative_residual.max()),
        "final_median_relative_secular_residual": float(relative_residual.median()),
        "out_of_bracket": int(out_of_bracket.sum()),
        "minimum_pole_distance": float(denominator.abs().amin()),
        "minimum_pole_distance_over_span": float(denominator.abs().amin()) / span,
        "near_deflation": int((update.abs() <= deflation_threshold).sum()),
        "exact_deflation": int((update == 0.0).sum()),
        "minimum_update_magnitude": float(update.abs().amin()),
        "rational_uses": rational_uses,
        "newton_uses": newton_uses,
        "bisection_uses": bisection_uses,
        "q_max_orthogonality": float((gram - identity).abs().amax()),
        "q_max_column_l1_orthogonality": float(
            (gram - identity).abs().sum(dim=0).max()
        ),
        "local_max_relative_eigen_residual": float(
            (local_residual / local_scale).max()
        ),
        "finite": bool(
            torch.isfinite(x).all()
            and torch.isfinite(vectors).all()
        ),
    }
    return x, vectors, metrics


def initial_problem(matrix, q0, q1, l0, l1):
    corner = matrix[480:512, 512:544].double()
    weight = torch.zeros(
        (N, 64), device=matrix.device, dtype=torch.float64
    )
    weight[:512, :32] = q0[480:512].mT.double()
    weight[512:, 32:] = q1[:32].mT.double() @ corner.mT
    diagonal = torch.cat((l0, l1)).double()
    order = diagonal.argsort()
    diagonal = diagonal[order]
    weight = weight[order]
    signed = []
    rhos = []
    scale = math.sqrt(0.5)
    for column in range(32):
        signed.append(scale * (weight[:, column] + weight[:, 32 + column]))
        rhos.append(1.0)
        signed.append(scale * (weight[:, column] - weight[:, 32 + column]))
        rhos.append(-1.0)
    updates = torch.stack(signed, dim=1)
    initial_basis = torch.zeros(
        (N, N), device=matrix.device, dtype=torch.float64
    )
    initial_basis[:512, :512] = q0.double()
    initial_basis[512:, 512:] = q1.double()
    initial_basis = initial_basis[:, order]
    return diagonal, updates, rhos, initial_basis


@torch.no_grad()
def solve(matrix, q0, q1, l0, l1, iterations):
    diagonal, remaining, rhos, basis = initial_problem(
        matrix, q0, q1, l0, l1
    )
    stages = []
    begin = time.perf_counter()
    first_exact_error = None
    for level, rho in enumerate(rhos):
        update = remaining[:, 0].contiguous()
        old_diagonal = diagonal
        diagonal, rotation, metrics = dpr1(
            old_diagonal, update, rho, iterations
        )
        if level == 0:
            exact = torch.linalg.eigvalsh(
                torch.diag(old_diagonal)
                + rho * update[:, None] * update[None, :]
            )
            first_exact_error = float((diagonal - exact).abs().max())
        basis = basis @ rotation
        if remaining.shape[1] > 1:
            remaining = rotation.mT @ remaining[:, 1:]
        else:
            remaining = remaining[:, :0]
        metrics.update({
            "level": level,
            "rho": rho,
            "first_level_exact_root_max_abs_error": (
                first_exact_error if level == 0 else None
            ),
            "basis_finite": bool(torch.isfinite(basis).all()),
        })
        stages.append(metrics)
        print(
            f"iter={iterations} level={level + 1:02d}/64 rho={rho:+.0f} "
            f"sec={metrics['final_max_relative_secular_residual']:.3e} "
            f"qorth={metrics['q_max_orthogonality']:.3e} "
            f"out={metrics['out_of_bracket']}",
            flush=True,
        )
        if not metrics["finite"] or not metrics["basis_finite"]:
            break
    wall_ms = 1.0e3 * (time.perf_counter() - begin)
    completed = len(stages)
    raw_checker = [False, "incomplete"]
    repaired_checker = [False, "incomplete"]
    repaired_orthogonality = None
    if completed == 64:
        vectors = basis.float()
        raw_checker = list(check_implementation(
            matrix[None], (vectors[None], diagonal.float()[None])
        ))
        identity = torch.eye(N, device=matrix.device)
        for _ in range(4):
            vectors = vectors @ (
                1.5 * identity - 0.5 * (vectors.mT @ vectors)
            )
        repaired_orthogonality = float(
            (vectors.mT @ vectors - identity).abs().sum(dim=0).max()
        )
        values = (vectors * (matrix @ vectors)).sum(dim=0)
        values, order = values.sort()
        vectors = vectors[:, order]
        repaired_checker = list(check_implementation(
            matrix[None], (vectors[None], values[None])
        ))
    return {
        "iterations": iterations,
        "levels_completed": completed,
        "wall_milliseconds": wall_ms,
        "first_level_exact_root_max_abs_error": first_exact_error,
        "maximum_stage_secular_residual": max(
            stage["final_max_relative_secular_residual"] for stage in stages
        ),
        "maximum_stage_q_orthogonality": max(
            stage["q_max_orthogonality"] for stage in stages
        ),
        "maximum_stage_local_eigen_residual": max(
            stage["local_max_relative_eigen_residual"] for stage in stages
        ),
        "total_out_of_bracket": sum(
            stage["out_of_bracket"] for stage in stages
        ),
        "total_near_deflation": sum(
            stage["near_deflation"] for stage in stages
        ),
        "total_exact_deflation": sum(
            stage["exact_deflation"] for stage in stages
        ),
        "minimum_pole_distance_over_span": min(
            stage["minimum_pole_distance_over_span"] for stage in stages
        ),
        "raw_checker": raw_checker,
        "polar_rayleigh_checker": repaired_checker,
        "polar_rayleigh_orthogonality": repaired_orthogonality,
        "stages": stages,
    }


@torch.no_grad()
def main():
    watchdog("startup")
    if int(torch.cuda.current_stream().cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("default stream required")
    exact, native, dense, panels, band, q0, q1, l0, l1, coupling = setup()
    result = {
        "experiment": "E781 sequential signed DPR1 safeguarded Newton/rational screen",
        "submission_sha256": EXPECTED_HASH,
        "matrices": list(MATRICES),
        "iteration_screen": list(ITERATIONS),
        "precision": "FP64 torch mathematical prototype",
        "update_order": "alternating +1,-1 for each coupling singular direction",
        "secondary_streams": False,
        "rows": [],
        "decision": "RUNNING",
    }
    for matrix_index in MATRICES:
        for iterations in ITERATIONS:
            row = solve(
                band[matrix_index], q0[matrix_index], q1[matrix_index],
                l0[matrix_index], l1[matrix_index], iterations,
            )
            row["matrix"] = matrix_index
            row["native"] = bool(matrix_index >= dense.shape[0])
            result["rows"].append(row)
            OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    passing = [
        row for row in result["rows"]
        if row["polar_rayleigh_checker"][0]
    ]
    if not passing:
        result["decision"] = "NO_GO_TEN_ITERATIONS_INCORRECT"
    else:
        minimum = min(row["iterations"] for row in passing)
        result["minimum_passing_iterations"] = minimum
        result["decision"] = (
            "ADVANCE_ECONOMICS" if minimum <= 8
            else "NO_GO_ONLY_TEN_ITERATIONS_PASSES"
        )
    result["submission_sha256_at_finish"] = source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    watchdog("finish")
    print(json.dumps({
        "rows": [{
            key: value for key, value in row.items() if key != "stages"
        } for row in result["rows"]],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
