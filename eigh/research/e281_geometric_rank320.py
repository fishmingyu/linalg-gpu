"""Rank-320 dominant-range candidate for LAPACK geometric n1024."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def rank320(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = 320
    padded_rank = 384
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    basis = eye[:, :, :rank].clone()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        torch.set_float32_matmul_precision("high")
        basis = data @ (data @ basis)
        torch.set_float32_matmul_precision("highest")
        basis = sub.cholesky_orthonormalize(
            basis,
            passes=1,
            ridge=3.0e-6,
            final_ridge=1.0e-7,
            inverse_precision="high",
        )
        torch.set_float32_matmul_precision("high")
        basis = data @ (data @ basis)
        torch.set_float32_matmul_precision("highest")
        seed = torch.empty(
            (batch, n, padded_rank), device=data.device, dtype=torch.float32
        )
        seed[:, :, :rank] = basis
        seed[:, :, rank:] = eye[:, :, rank:padded_rank]
        full = sub.compact_wy_orthogonalize_1024x384(
            None,
            seed,
            complete=True,
            newton_steps=1,
            newton_precision="high",
        )
        basis = full[:, :, :rank]
        complement = full[:, :, rank:]
        projected = basis.mT @ data @ basis
        rotation, dominant_values = sub.owned_eigh_n320(projected)
        dominant = basis @ rotation
        return sub._merge_geometric352_output(
            complement, dominant, dominant_values
        )
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched():
    original = sub._lowrank_geometric352_eigh
    sub._lowrank_geometric352_eigh = rank320
    try:
        yield
    finally:
        sub._lowrank_geometric352_eigh = original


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


def matrix(seed: int, batch: int = 60):
    return generate_input(
        batch,
        1024,
        0,
        benchmark_input_seed(seed),
        "lapack_dense_geometric_spectrum",
    )


@torch.no_grad()
def main() -> None:
    data = matrix(780007)
    baseline, baseline_samples, baseline_output = timed(
        lambda: sub.custom_kernel(data)
    )
    with patched():
        candidate, candidate_samples, candidate_output = timed(
            lambda: sub.custom_kernel(data)
        )
    print(
        f"baseline_ms={baseline:.6f} samples={baseline_samples} "
        f"correct={check_implementation(data, baseline_output)}",
        flush=True,
    )
    print(
        f"candidate_ms={candidate:.6f} speedup={baseline/candidate:.4f} "
        f"samples={candidate_samples} "
        f"correct={check_implementation(data, candidate_output)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
