"""E934: mathematical convergence gate for mixed1024 block Jacobi.

This intentionally uses framework gathers and local ``torch.linalg.eigh``.
It is not a performance candidate.  The question is whether two or three
cyclic sweeps can replace dense-to-band, scalar bulge chasing, tridiagonal
inverse iteration, and reflector replay before a B200-native implementation
is justified.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


EXPECTED_HASH = "9f91a3eec35a3d3a07cd9a49519e312fe85a3d9caf448b3be291141599ff78a7"
OUTPUT = ROOT / "results/e934_mixed1024_block_jacobi_math_9f91a3ee.json"


def route_masks(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return dense, repeated, clustered, ~(dense | repeated | clustered)


def schedule(blocks: int):
    players = list(range(blocks))
    rounds = []
    for _ in range(blocks - 1):
        rounds.append(
            [(players[i], players[-1 - i]) for i in range(blocks // 2)]
        )
        players = [players[0], players[-1], *players[1:-1]]
    return rounds


def paired_indices(pairs, block: int, device: torch.device):
    rows = []
    for left, right in pairs:
        rows.append(
            torch.cat(
                (
                    torch.arange(left * block, (left + 1) * block, device=device),
                    torch.arange(right * block, (right + 1) * block, device=device),
                )
            )
        )
    return torch.stack(rows)


def apply_columns(
    matrix: torch.Tensor, rotation: torch.Tensor, indices: torch.Tensor
) -> torch.Tensor:
    batch, n, _ = matrix.shape
    pairs, width = indices.shape
    flat = indices.reshape(-1)
    selected = matrix.index_select(2, flat)
    selected = selected.reshape(batch, n, pairs, width).permute(0, 2, 1, 3)
    selected = torch.bmm(
        selected.reshape(batch * pairs, n, width),
        rotation.reshape(batch * pairs, width, width),
    )
    selected = selected.reshape(batch, pairs, n, width).permute(0, 2, 1, 3)
    selected = selected.reshape(batch, n, pairs * width)
    output = torch.empty_like(matrix)
    output.index_copy_(2, flat, selected)
    return output


@torch.no_grad()
def one_sweep(matrix: torch.Tensor, vectors: torch.Tensor, block: int):
    batch, n, _ = matrix.shape
    round_times = []
    for pairs in schedule(n // block):
        indices = paired_indices(pairs, block, matrix.device)
        local = matrix[:, indices[:, :, None], indices[:, None, :]]
        local = local.reshape(batch * len(pairs), 2 * block, 2 * block)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        _, rotation = torch.linalg.eigh(local)
        # A locally sorted EVD may swap whole left/right subspaces and makes
        # a cyclic Jacobi sweep oscillate.  Keep the b eigenvectors with the
        # largest energy in the original left coordinates on the left; the
        # complementary b vectors stay on the right.  This is the standard
        # block-oriented (closest-subspace) assignment.
        left_energy = rotation[:, :block, :].square().sum(dim=1)
        left = left_energy.topk(block, dim=1).indices
        right = left_energy.topk(block, dim=1, largest=False).indices
        order = torch.cat((left, right), dim=1)
        rotation = rotation.gather(
            2, order[:, None, :].expand(-1, 2 * block, -1)
        )
        rotation = rotation.reshape(batch, len(pairs), 2 * block, 2 * block)
        matrix = apply_columns(matrix, rotation, indices)
        matrix = apply_columns(matrix.mT, rotation, indices).mT
        # Remove association-induced asymmetry before the next local EVD.
        matrix = 0.5 * (matrix + matrix.mT)
        vectors = apply_columns(vectors, rotation, indices)
        end.record(); end.synchronize()
        round_times.append(float(begin.elapsed_time(end)))
    return matrix, vectors, round_times


@torch.no_grad()
def factors(original: torch.Tensor, vectors: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    vectors = vectors @ gram
    values = (vectors * (original @ vectors)).sum(dim=1)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, original.shape[-1], -1)
    )
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@torch.no_grad()
def run(original: torch.Tensor, block: int, sweeps: int = 6):
    batch, n, _ = original.shape
    matrix = original.clone()
    vectors = torch.eye(n, device=original.device).expand(batch, -1, -1).clone()
    rows = []
    for sweep in range(1, sweeps + 1):
        matrix, vectors, round_times = one_sweep(matrix, vectors, block)
        off = matrix - torch.diag_embed(
            matrix.diagonal(dim1=-2, dim2=-1)
        )
        relative_off_l1 = (
            off.abs().sum(dim=1).amax(dim=1)
            / original.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
        )
        output = factors(original, vectors)
        checker = list(check_implementation(original, output))
        row = {
            "sweep": sweep,
            "checker": checker,
            "relative_off_l1_max": float(relative_off_l1.amax()),
            "relative_off_l1_median": float(relative_off_l1.median()),
            "round_time_sum_ms": sum(round_times),
            "round_time_median_ms": statistics.median(round_times),
            "round_times_ms": round_times,
        }
        rows.append(row)
        print(block, sweep, row, flush=True)
        if checker[0]:
            break
    return rows


def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    exact = data[route_masks(data)[3]].contiguous()
    # One representative of each exact profile is enough for the first
    # convergence gate; the complete exact31 batch follows only if it passes.
    representatives = exact[:6].contiguous()
    prior = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    screened = {
        str(block): run(representatives, block)
        for block in (64, 128)
    }
    passing = [
        int(block)
        for block, rows in screened.items()
        if any(row["checker"][0] for row in rows)
    ]
    complete = {}
    for block in passing:
        complete[str(block)] = run(exact, block)
    torch.set_float32_matmul_precision(prior)
    result = {
        "experiment": "E934 mixed1024 exact31 block-Jacobi convergence gate",
        "submission_sha256": digest,
        "exact_batch": int(exact.shape[0]),
        "screen_batch": int(representatives.shape[0]),
        "screened": screened,
        "passing_blocks": passing,
        "complete_exact31": complete,
        "decision": "KERNEL_PROTOTYPE" if complete else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
