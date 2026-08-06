"""E756: mathematical prototype for a B32 block-secular n1024 solver.

This deliberately uses PyTorch's FP64 64x64 eigensolvers for the secular
inertia oracle.  It is a correctness/economics checkpoint, not the final
kernel.  The production direction is a fixed-32/64 CUDA inertia microkernel.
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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "02329dcc41090bca493b76e46867f28d3093ea637adf330a4b9cec0b75631f82"
OUTPUT = ROOT / "results/e756_block_secular1024_math.json"
N = 1024
B = 32
BLOCKS = N // B
SECULAR_RANK = 64
BISECTION_STEPS = 22


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def route_masks(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return dense, repeated, clustered, ~(dense | repeated | clustered)


def direct_secular_factors(
    matrix: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
    l0: torch.Tensor,
    l1: torch.Tensor,
):
    # The only cross-half entries of a half-bandwidth-32 matrix live in this
    # 32x32 corner.  In the two half eigenbases K = F G.T exactly; no 512 SVD
    # or rank truncation is needed.
    corner = matrix[480:512, 512:544]
    w = torch.zeros((N, SECULAR_RANK), device=matrix.device)
    w[:512, :32] = q0[480:512, :].mT
    w[512:, 32:] = q1[:32, :].mT @ corner.mT
    diagonal = torch.cat((l0, l1))
    order = diagonal.argsort()
    return diagonal[order].double(), w[order].double()


def secular_inertia(
    shifts: torch.Tensor,
    diagonal: torch.Tensor,
    w: torch.Tensor,
    coupling: torch.Tensor,
):
    denominator = diagonal[None, :] - shifts[:, None]
    secular = coupling[None] + (
        w.mT[None] / denominator[:, None, :]
    ) @ w[None]
    secular_values = torch.linalg.eigvalsh(secular)
    return (
        (denominator < 0.0).sum(dim=1)
        + (secular_values > 0.0).sum(dim=1)
        - 32
    )


def secular_roots(
    matrix: torch.Tensor,
    diagonal: torch.Tensor,
    w: torch.Tensor,
    coupling: torch.Tensor,
):
    target = torch.arange(N, device=matrix.device)
    lower_index = (target - SECULAR_RANK).clamp(0, N - 1)
    upper_index = (target + SECULAR_RANK).clamp(0, N - 1)
    lower = diagonal[lower_index].clone()
    upper = diagonal[upper_index].clone()
    radius = matrix.abs().sum(dim=1)
    global_lower = float((matrix.diagonal() - radius).min()) - 1.0
    global_upper = float((matrix.diagonal() + radius).max()) + 1.0
    lower[:SECULAR_RANK] = global_lower
    upper[-SECULAR_RANK:] = global_upper
    lower -= 1.0e-6
    upper += 1.0e-6
    for _ in range(BISECTION_STEPS):
        midpoint = 0.5 * (lower + upper)
        count = secular_inertia(midpoint, diagonal, w, coupling)
        lower = torch.where(count <= target, midpoint, lower)
        upper = torch.where(count <= target, upper, midpoint)
    return (0.5 * (lower + upper)).float(), float((upper - lower).max())


def block_inverse_vectors(matrix: torch.Tensor, shifts: torch.Tensor):
    identity32 = torch.eye(B, device=matrix.device)
    eigen = torch.arange(N, device=matrix.device)[:, None]
    coordinate = torch.arange(N, device=matrix.device)[None, :]
    right_hand_side = torch.where(
        ((eigen * 1103515245 + coordinate * 12345 + 17) & 1) == 0,
        1.0,
        -1.0,
    )

    schur = (
        matrix[:B, :B][None]
        - shifts[:, None, None] * identity32
    )
    rhs = right_hand_side[:, :B, None]
    schur_blocks = [schur]
    rhs_blocks = [rhs]
    for block in range(1, BLOCKS):
        cross = matrix[
            (block - 1) * B : block * B,
            block * B : (block + 1) * B,
        ]
        solved_cross = torch.linalg.solve(
            schur, cross[None].expand(N, -1, -1)
        )
        solved_rhs = torch.linalg.solve(schur, rhs)
        diagonal = matrix[
            block * B : (block + 1) * B,
            block * B : (block + 1) * B,
        ]
        schur = (
            diagonal[None]
            - shifts[:, None, None] * identity32
            - cross.mT[None] @ solved_cross
        )
        rhs = (
            right_hand_side[:, block * B : (block + 1) * B, None]
            - cross.mT[None] @ solved_rhs
        )
        schur_blocks.append(schur)
        rhs_blocks.append(rhs)

    solution = [None] * BLOCKS
    solution[-1] = torch.linalg.solve(
        schur_blocks[-1], rhs_blocks[-1]
    )
    for block in range(BLOCKS - 2, -1, -1):
        cross = matrix[
            block * B : (block + 1) * B,
            (block + 1) * B : (block + 2) * B,
        ]
        solution[block] = torch.linalg.solve(
            schur_blocks[block],
            rhs_blocks[block] - cross[None] @ solution[block + 1],
        )
    vectors = torch.cat(solution, dim=1)[:, :, 0]
    return vectors / vectors.norm(dim=1, keepdim=True)


@torch.no_grad()
def solve_one(
    matrix: torch.Tensor,
    q0: torch.Tensor,
    q1: torch.Tensor,
    l0: torch.Tensor,
    l1: torch.Tensor,
    coupling: torch.Tensor,
):
    diagonal, w = direct_secular_factors(matrix, q0, q1, l0, l1)
    values, interval = secular_roots(matrix, diagonal, w, coupling)
    # The secular roots need only identify a point much closer to the target
    # than to its neighbours.  A shifted block inverse solve recovers the
    # vector much more robustly than evaluating the near-pole secular null.
    vectors = block_inverse_vectors(matrix, values + 1.0e-6).mT
    identity = torch.eye(N, device=matrix.device)
    for _ in range(2):
        gram = vectors.mT @ vectors
        vectors = vectors @ (1.5 * identity - 0.5 * gram)
    values = (vectors * (matrix @ vectors)).sum(dim=0)
    values, order = values.sort()
    return vectors[:, order], values, interval


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    if int(torch.cuda.current_stream().cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("default CUDA queue required")

    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, _, _, exact_mask = route_masks(data)
    exact = data[exact_mask].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense_input = exact[~native].contiguous()
    native_input = exact[native].contiguous()
    reduced, panels = sub.dense_to_band32(
        dense_input,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
    )
    band = torch.cat((reduced, native_input), dim=0)
    count = band.shape[0]

    halves = torch.cat(
        (band[:, :512, :512], band[:, 512:, 512:]), dim=0
    ).contiguous()
    _, half_output = sub._mixed512_owned_exact_packed(
        halves[:0], halves, 0
    )
    half_q, half_l = half_output
    q0, q1 = half_q[:count], half_q[count:]
    l0, l1 = half_l[:count], half_l[count:]
    coupling = torch.zeros((64, 64), device=band.device, dtype=torch.float64)
    coupling[:32, 32:] = torch.eye(
        32, device=band.device, dtype=torch.float64
    )
    coupling[32:, :32] = torch.eye(
        32, device=band.device, dtype=torch.float64
    )

    begin = time.perf_counter()
    vectors = []
    values = []
    intervals = []
    individual = []
    for matrix in range(count):
        local_begin = time.perf_counter()
        q, l, interval = solve_one(
            band[matrix], q0[matrix], q1[matrix],
            l0[matrix], l1[matrix], coupling,
        )
        torch.cuda.synchronize()
        local_check = check_implementation(
            band[matrix : matrix + 1], (q[None], l[None])
        )
        individual.append({
            "matrix": matrix,
            "native_band": bool(matrix >= dense_input.shape[0]),
            "checker": list(local_check),
            "interval_max": interval,
            "wall_seconds": time.perf_counter() - local_begin,
        })
        print(
            f"matrix={matrix:02d} native={matrix >= dense_input.shape[0]} "
            f"pass={local_check[0]} interval={interval:.3e}",
            flush=True,
        )
        vectors.append(q)
        values.append(l)
    band_vectors = torch.stack(vectors)
    band_values = torch.stack(values)
    secular_wall = time.perf_counter() - begin

    dense_count = dense_input.shape[0]
    dense_vectors = sub.dense_panel_backtransform(
        band_vectors[:dense_count].contiguous(),
        panels,
        precision="highest",
    )
    output_q = torch.empty_like(exact)
    output_l = torch.empty(exact.shape[:-1], device=exact.device)
    output_q[~native] = dense_vectors
    output_l[~native] = band_values[:dense_count]
    output_q[native] = band_vectors[dense_count:]
    output_l[native] = band_values[dense_count:]
    checker = check_implementation(exact, (output_q, output_l))

    result = {
        "experiment": "E756 block-secular B32 n1024 mathematical prototype",
        "submission_sha256": EXPECTED_HASH,
        "counts": {
            "exact": int(exact.shape[0]),
            "dense_reduced": int(dense_count),
            "native_band": int(native_input.shape[0]),
            "half_leaves": int(halves.shape[0]),
        },
        "algorithm": {
            "half_solver": "production owned n512 B32 solver",
            "secular_rank": SECULAR_RANK,
            "secular_precision": "FP64 oracle prototype",
            "bisection_steps": BISECTION_STEPS,
            "vector_solver": "FP32 block-Thomas inverse iteration",
            "polar_steps": 2,
        },
        "individual": individual,
        "exact31_checker": list(checker),
        "secular_python_wall_seconds": secular_wall,
        "submission_modified": False,
        "decision": "MATH_GO" if checker[0] else "MATH_NO_GO",
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "counts": result["counts"],
        "exact31_checker": result["exact31_checker"],
        "wall_seconds": secular_wall,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
