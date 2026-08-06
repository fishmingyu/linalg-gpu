"""Reuse n1024 route row energies for a zero-GEMM geometric-spectrum gate.

For a Haar-planted symmetric matrix, d=diag(A^2) obeys

  E sum(d_i^2) = ((tr A^2)^2 + 2 tr A^4) / (n + 2).

The existing route kernel already computes every d_i.  This prototype derives
the participation ratio from those values, rejects sparse/banded matrices via
far-off-diagonal samples, and falls back to the proven eight-Walsh gate for
under/overflow magnitude cases.  It adds no new full-matrix read.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@triton.jit
def _fast_gate_kernel(
    data,
    row_energy,
    stats,
    output,
    batch,
    BLOCK_BATCH: tl.constexpr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    matrix = tl.arange(0, BLOCK_BATCH)
    columns = tl.arange(0, BLOCK_N)
    mask = matrix < batch
    rows = tl.load(
        row_energy + matrix[:, None] * N + columns[None, :],
        mask=mask[:, None] & (columns[None, :] < N),
        other=0.0,
    )
    frob2 = tl.load(stats + matrix * 4 + 1, mask=mask, other=0.0)
    row4 = tl.sum(rows * rows, axis=1)
    denominator = 0.5 * ((N + 2.0) * row4 - frob2 * frob2)
    participation = (frob2 * frob2) / tl.maximum(denominator, 1.0e-30)

    sample = tl.arange(0, 8)
    sample_rows = sample * 64
    sample_columns = (N - 1) - sample * 64
    addresses = (
        data
        + matrix[:, None] * N * N
        + sample_rows[None, :] * N
        + sample_columns[None, :]
    )
    # Every sampled long chord must be populated.  Using max would admit a
    # wide-but-still-banded matrix when only one chord happened to survive.
    far = tl.min(
        tl.abs(tl.load(addresses, mask=mask[:, None], other=0.0)), axis=1
    )
    scale = tl.sqrt(tl.maximum(frob2, 0.0)) / N
    dense = far > 1.0e-6 * scale
    finite = (frob2 == frob2) & (denominator == denominator)
    magnitude_safe = (
        finite
        & (frob2 > 1.0e-20)
        & (frob2 < 1.0e20)
        & (denominator > 1.0e-20)
    )
    geometric = (
        magnitude_safe
        & dense
        & (participation > 45.0)
        & (participation < 90.0)
    )
    all_safe = tl.min(tl.where(mask, magnitude_safe, 1), axis=0)
    all_geometric = tl.min(tl.where(mask, geometric, 1), axis=0)
    state = tl.where(all_safe, all_geometric, -1)
    tl.store(output, state.to(tl.int32))


class FastRoute:
    def __init__(self):
        self.state = None
        self.original_gate = sub.is_lapack_geometric_1024

    def route(self, data: torch.Tensor):
        batch, n, _ = data.shape
        row_energy = torch.empty((batch, n), device=data.device)
        diagonal = torch.empty_like(row_energy)
        stats = torch.empty((batch, 4), device=data.device)
        total_rows = batch * n
        sub._e094_n1024_row_stats[(triton.cdiv(total_rows, 8),)](
            data,
            row_energy,
            diagonal,
            total_rows,
            N=n,
            BLOCK_ROWS=8,
            BLOCK_N=1024,
            num_warps=8,
            num_stages=1,
        )
        sub._e094_n1024_matrix_stats[(batch,)](
            row_energy,
            diagonal,
            stats,
            N=n,
            BLOCK_N=1024,
            num_warps=8,
            num_stages=1,
        )
        flags = torch.empty((), device=data.device, dtype=torch.int32)
        repeated = torch.empty((batch,), device=data.device, dtype=torch.bool)
        sub._e094_n1024_route_flags[(1,)](
            data,
            stats,
            flags,
            repeated,
            batch,
            BLOCK_BATCH=triton.next_power_of_2(batch),
            num_warps=4,
            num_stages=1,
        )
        self.state = torch.empty((), device=data.device, dtype=torch.int32)
        _fast_gate_kernel[(1,)](
            data,
            row_energy,
            stats,
            self.state,
            batch,
            BLOCK_BATCH=triton.next_power_of_2(batch),
            N=n,
            BLOCK_N=1024,
            num_warps=8,
            num_stages=1,
        )
        return int(flags.item()), repeated

    def gate(self, data: torch.Tensor):
        state = int(self.state.item())
        if state < 0:
            return self.original_gate(data)
        return bool(state)


@contextmanager
def use_fast_gate():
    route = FastRoute()
    original_route = sub._e094_fused_n1024_route
    original_gate = sub.is_lapack_geometric_1024
    sub._e094_fused_n1024_route = route.route
    sub.is_lapack_geometric_1024 = route.gate
    try:
        yield route
    finally:
        sub._e094_fused_n1024_route = original_route
        sub.is_lapack_geometric_1024 = original_gate


def timed(function, repeats=9, warmup=3):
    for _ in range(warmup):
        output = function()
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
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=780007)
    args = parser.parse_args()
    matrix = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(args.seed),
        "lapack_dense_geometric_spectrum",
    )
    baseline, baseline_samples, baseline_output = timed(
        lambda: sub.custom_kernel(matrix)
    )
    with use_fast_gate() as route:
        candidate, candidate_samples, candidate_output = timed(
            lambda: sub.custom_kernel(matrix)
        )
        state = int(route.state.item())
    baseline_good, baseline_message = check_implementation(
        matrix, baseline_output
    )
    candidate_good, candidate_message = check_implementation(
        matrix, candidate_output
    )
    print(
        f"baseline_ms={baseline:.6f} samples={baseline_samples} "
        f"correct={baseline_good} {baseline_message}",
        flush=True,
    )
    print(
        f"candidate_ms={candidate:.6f} speedup={baseline / candidate:.4f} "
        f"state={state} samples={candidate_samples} "
        f"correct={candidate_good} {candidate_message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
