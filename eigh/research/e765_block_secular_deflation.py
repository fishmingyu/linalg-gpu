"""E765: pole-aware block-secular correctness checkpoint for mixed n1024.

This is deliberately a mathematical prototype.  The 64x64 secular inertia
and null-space work is evaluated in FP64 with torch operations.  A production
candidate would replace those operations with fixed-size CUDA kernels.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation
from research import e756_block_secular1024_math as base
from research.e757_block_secular_cluster_repair import setup


EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
OUTPUT = ROOT / "results/e765_block_secular_deflation.json"
STEPS = 38
NEWTON_STEPS = 0
DETERMINANT_NEWTON_STEPS = 0
CERTIFIED_CONTINUATION_STEPS = 0
CERTIFICATION_DELTA_SCALE = 1.0e-8
MIXED_GRAM = False


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def stable_secular_inertia(shifts, diagonal, weights, coupling):
    raw_denominator = diagonal[None, :] - shifts[:, None]
    floor = 1.0e-14 * max(float(diagonal[-1] - diagonal[0]), 1.0)
    denominator = torch.where(
        raw_denominator.abs() < floor,
        torch.where(raw_denominator >= 0.0, floor, -floor),
        raw_denominator,
    )
    secular = coupling[None] + (
        weights.mT[None] / denominator[:, None, :]
    ) @ weights[None]
    scale = secular.abs().amax(dim=(1, 2)).clamp_min(1.0)
    secular_values = torch.linalg.eigvalsh(
        secular / scale[:, None, None]
    )
    return (
        (raw_denominator < 0.0).sum(dim=1)
        + (secular_values > 0.0).sum(dim=1)
        - 32
    )


def roots64(matrix, diagonal, weights, coupling):
    target = torch.arange(1024, device=matrix.device)
    lower = diagonal[(target - 64).clamp(0, 1023)].clone()
    upper = diagonal[(target + 64).clamp(0, 1023)].clone()
    radius = matrix.double().abs().sum(dim=1)
    lower[:64] = float((matrix.diagonal().double() - radius).min()) - 1.0
    upper[-64:] = float((matrix.diagonal().double() + radius).max()) + 1.0
    lower -= 1.0e-10
    upper += 1.0e-10
    weights32 = weights.float()
    for _ in range(STEPS):
        midpoint = 0.5 * (lower + upper)
        if MIXED_GRAM:
            denominator = diagonal[None, :] - midpoint[:, None]
            reciprocal = (1.0 / denominator).clamp(
                -1.0e20, 1.0e20
            ).float()
            secular32 = (
                weights32.mT[None] * reciprocal[:, None, :]
            ) @ weights32[None]
            secular = coupling[None] + secular32.double()
            scale = secular.abs().amax(dim=(1, 2)).clamp_min(1.0)
            secular_values = torch.linalg.eigvalsh(
                secular / scale[:, None, None]
            )
            count = (
                (denominator < 0.0).sum(dim=1)
                + (secular_values > 0.0).sum(dim=1)
                - 32
            )
        else:
            count = stable_secular_inertia(
                midpoint, diagonal, weights, coupling
            )
        lower = torch.where(count <= target, midpoint, lower)
        upper = torch.where(count <= target, upper, midpoint)
    values = 0.5 * (lower + upper)
    for _ in range(DETERMINANT_NEWTON_STEPS):
        raw_denominator = diagonal[None, :] - values[:, None]
        denominator_floor = 1.0e-14 * max(
            float(diagonal[-1] - diagonal[0]), 1.0
        )
        denominator = torch.where(
            raw_denominator.abs() < denominator_floor,
            torch.where(
                raw_denominator >= 0.0,
                denominator_floor,
                -denominator_floor,
            ),
            raw_denominator,
        )
        secular = coupling[None] + (
            weights.mT[None] / denominator[:, None, :]
        ) @ weights[None]
        derivative = (
            weights.mT[None] / denominator.square()[:, None, :]
        ) @ weights[None]
        logarithmic_derivative = torch.linalg.solve(
            secular, derivative
        ).diagonal(dim1=-2, dim2=-1).sum(dim=1)
        logarithmic_derivative -= (1.0 / denominator).sum(dim=1)
        secular_values = torch.linalg.eigvalsh(secular)
        count = (
            (denominator < 0.0).sum(dim=1)
            + (secular_values > 0.0).sum(dim=1)
            - 32
        )
        lower = torch.where(count <= target, values, lower)
        upper = torch.where(count <= target, upper, values)
        candidate = values - 1.0 / logarithmic_derivative
        width = upper - lower
        candidate = candidate.clamp(
            min=lower + 1.0e-6 * width,
            max=upper - 1.0e-6 * width,
        )
        near_pole = (
            diagonal[None, :] - candidate[:, None]
        ).abs().amin(dim=1) < denominator_floor
        candidate = torch.where(
            near_pole, 0.5 * (lower + upper), candidate
        )
        values = torch.where(torch.isfinite(candidate), candidate, values)
    if CERTIFIED_CONTINUATION_STEPS:
        span = max(float(diagonal[-1] - diagonal[0]), 1.0)
        delta = CERTIFICATION_DELTA_SCALE * span
        count_below = stable_secular_inertia(
            values - delta, diagonal, weights, coupling
        )
        count_above = stable_secular_inertia(
            values + delta, diagonal, weights, coupling
        )
        certified = (count_below <= target) & (count_above > target)
        active = ~certified
        for _ in range(CERTIFIED_CONTINUATION_STEPS):
            midpoint = 0.5 * (lower + upper)
            count = stable_secular_inertia(
                midpoint, diagonal, weights, coupling
            )
            lower = torch.where(
                active & (count <= target), midpoint, lower
            )
            upper = torch.where(
                active & (count > target), midpoint, upper
            )
        values = torch.where(active, 0.5 * (lower + upper), values)
    for _ in range(NEWTON_STEPS):
        denominator = diagonal[None, :] - values[:, None]
        secular = coupling[None] + (
            weights.mT[None] / denominator[:, None, :]
        ) @ weights[None]
        secular_values, secular_vectors = torch.linalg.eigh(secular)
        null_index = secular_values.abs().argmin(dim=1)
        row = torch.arange(1024, device=matrix.device)
        null_vector = secular_vectors[row, :, null_index]
        image = (weights @ null_vector[:, :, None]).squeeze(-1)
        derivative = (image.square() / denominator.square()).sum(dim=1)
        candidate = values - secular_values[row, null_index] / derivative
        width = upper - lower
        values = candidate.clamp(
            min=lower + 1.0e-6 * width,
            max=upper - 1.0e-6 * width,
        )
    return values, float((upper - lower).max())


@torch.no_grad()
def solve_one(
    matrix, q0, q1, l0, l1, coupling, *,
    pole_scale=1.0e-6, weight_scale=1.0e-7, polar_steps=4,
):
    corner = matrix[480:512, 512:544].double()
    raw_weights = torch.zeros(
        (1024, 64), device=matrix.device, dtype=torch.float64
    )
    raw_weights[:512, :32] = q0[480:512].mT.double()
    raw_weights[512:, 32:] = q1[:32].mT.double() @ corner.mT
    raw_diagonal = torch.cat((l0, l1)).double()
    order = raw_diagonal.argsort()
    diagonal = raw_diagonal[order]
    weights = raw_weights[order]
    values, interval = roots64(matrix, diagonal, weights, coupling)

    raw_denominator = diagonal[None, :] - values[:, None]
    span = max(float(values[-1] - values[0]), 1.0)
    denominator_floor = 1.0e-12 * span
    denominator = torch.where(
        raw_denominator.abs() < denominator_floor,
        torch.where(
            raw_denominator >= 0.0,
            denominator_floor,
            -denominator_floor,
        ),
        raw_denominator,
    )
    secular = coupling[None] + (
        weights.mT[None] / denominator[:, None, :]
    ) @ weights[None]
    secular_values, secular_vectors = torch.linalg.eigh(secular)
    null_index = secular_values.abs().argmin(dim=1)
    row = torch.arange(1024, device=matrix.device)
    null_vector = secular_vectors[row, :, null_index]
    spectral_vectors = -(
        weights @ null_vector[:, :, None]
    ).squeeze(-1) / denominator

    # Weakly coupled poles are true numerical deflations.  Evaluating the
    # rational secular vector at such a pole creates 0/0 and duplicate
    # columns; retain the corresponding half-eigenvector exactly instead.
    pole_distance, pole_index = raw_denominator.abs().min(dim=1)
    pole_weight = weights[pole_index].norm(dim=1)
    deflated = (
        (pole_distance < pole_scale * span)
        & (pole_weight < weight_scale * span)
    )
    spectral_vectors = spectral_vectors / spectral_vectors.norm(
        dim=1, keepdim=True
    )
    spectral_vectors[deflated] = 0.0
    spectral_vectors[deflated, pole_index[deflated]] = 1.0

    unsorted = torch.empty_like(spectral_vectors)
    unsorted[:, order] = spectral_vectors
    vectors = torch.cat(
        (
            q0.double() @ unsorted[:, :512].mT,
            q1.double() @ unsorted[:, 512:].mT,
        ),
        dim=0,
    ).float()
    identity = torch.eye(1024, device=matrix.device)
    initial_orthogonality = float(
        (vectors.mT @ vectors - identity).abs().sum(dim=0).max()
    )
    for _ in range(polar_steps):
        vectors = vectors @ (
            1.5 * identity - 0.5 * (vectors.mT @ vectors)
        )
    values = (vectors * (matrix @ vectors)).sum(dim=0)
    values, output_order = values.sort()
    return (
        vectors[:, output_order],
        values,
        interval,
        int(deflated.sum()),
        initial_orthogonality,
    )


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    exact, native, dense, panels, band, q0, q1, l0, l1, coupling = setup()
    index = torch.arange(1024, device=band.device)
    keep = (index[:, None] - index[None, :]).abs() <= 32
    truncated = torch.where(keep[None], band, 0.0)

    rows = []
    vectors = []
    values = []
    begin = time.perf_counter()
    for matrix in range(band.shape[0]):
        local_begin = time.perf_counter()
        q, l, interval, deflated, initial_orthogonality = solve_one(
            truncated[matrix], q0[matrix], q1[matrix],
            l0[matrix], l1[matrix], coupling,
        )
        adaptive_deflation = False
        if deflated < 200 and initial_orthogonality > 0.25:
            q, l, interval, deflated, initial_orthogonality = solve_one(
                truncated[matrix], q0[matrix], q1[matrix],
                l0[matrix], l1[matrix], coupling,
                pole_scale=1.0e-5, weight_scale=3.0e-6,
            )
            adaptive_deflation = True
        torch.cuda.synchronize()
        checked = check_implementation(
            truncated[matrix : matrix + 1], (q[None], l[None])
        )
        row = {
            "matrix": matrix,
            "native": bool(matrix >= dense.shape[0]),
            "checker": list(checked),
            "interval": interval,
            "deflated": deflated,
            "initial_orthogonality": initial_orthogonality,
            "adaptive_deflation": adaptive_deflation,
            "milliseconds": (time.perf_counter() - local_begin) * 1.0e3,
        }
        rows.append(row)
        vectors.append(q)
        values.append(l)
        print(
            f"matrix={matrix:02d} native={row['native']} "
            f"pass={checked[0]} deflated={deflated} "
            f"orth0={initial_orthogonality:.3g}",
            flush=True,
        )
    torch.cuda.synchronize()
    band_milliseconds = (time.perf_counter() - begin) * 1.0e3
    vectors = torch.stack(vectors)
    values = torch.stack(values)

    dense_count = dense.shape[0]
    dense_vectors = sub.dense_panel_backtransform(
        vectors[:dense_count].contiguous(), panels, precision="highest"
    )
    native_vectors = vectors[dense_count:]
    native_input = exact[native].contiguous()
    dense_values = (dense_vectors * (dense @ dense_vectors)).sum(dim=1)
    dense_values, dense_order = dense_values.sort(dim=1)
    dense_vectors = torch.gather(
        dense_vectors, 2,
        dense_order[:, None, :].expand(-1, 1024, -1),
    )
    native_values = (
        native_vectors * (native_input @ native_vectors)
    ).sum(dim=1)
    native_values, native_order = native_values.sort(dim=1)
    native_vectors = torch.gather(
        native_vectors, 2,
        native_order[:, None, :].expand(-1, 1024, -1),
    )
    exact_vectors = torch.empty_like(exact)
    exact_values = torch.empty(
        (exact.shape[0], 1024), device=exact.device
    )
    exact_vectors[~native] = dense_vectors
    exact_values[~native] = dense_values
    exact_vectors[native] = native_vectors
    exact_values[native] = native_values
    final_check = check_implementation(
        exact, (exact_vectors, exact_values)
    )

    result = {
        "experiment": "E765 pole-aware block-secular n1024 checkpoint",
        "submission_sha256": EXPECTED_HASH,
        "band_rows": rows,
        "band_passes": sum(bool(row["checker"][0]) for row in rows),
        "band_count": len(rows),
        "band_milliseconds": band_milliseconds,
        "final_exact_checker": list(final_check),
        "decision": (
            "ADVANCE_KERNELIZATION"
            if all(row["checker"][0] for row in rows) and final_check[0]
            else "MATH_NO_GO"
        ),
        "submission_modified": False,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "band_passes": result["band_passes"],
        "band_count": result["band_count"],
        "final_exact_checker": result["final_exact_checker"],
    }, indent=2))


if __name__ == "__main__":
    main()
