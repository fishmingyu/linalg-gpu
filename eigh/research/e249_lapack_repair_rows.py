"""Tune the unconditional second-stage LAPACK-even repair batch."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def guarded_with_rows(data: torch.Tensor, repair_rows: int):
    vectors, values, risk = sub._lapack_even_fast_solver(
        data, child_low_precision_sign=False, return_risk=True
    )
    batch, n, _ = data.shape
    repair_rows = min(batch, repair_rows)
    row_indices = risk[:, 1].topk(repair_rows).indices
    local_data = data[row_indices]
    local_vectors = vectors[row_indices]
    local_values = values[row_indices]
    products = local_data @ local_vectors
    residual_energy = (
        products - local_vectors * local_values[:, None, :]
    ).square().sum(dim=1)
    column_indices = residual_energy.topk(128, dim=1).indices
    gather = column_indices[:, None, :].expand(-1, n, -1)
    selected = local_vectors.gather(2, gather)
    selected_products = products.gather(2, gather)
    projected = selected.mT @ selected_products
    projected = 0.5 * (projected + projected.mT)
    rotation, repaired_values = sub._e196_lapack_n128_leaf_eigh(projected)
    local_vectors = local_vectors.clone()
    local_vectors.scatter_(2, gather, selected @ rotation)
    local_values = local_values.clone()
    local_values.scatter_(1, column_indices, repaired_values)
    local_values, order = local_values.sort(dim=1)
    local_vectors = local_vectors.gather(
        2, order[:, None, :].expand(-1, n, -1)
    )

    repaired_products = local_data @ local_vectors
    repaired_residual = (
        repaired_products - local_vectors * local_values[:, None, :]
    ).abs().sum(dim=1).amax(dim=1)
    matrix_scale = local_data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-20)
    scaled_residual = repaired_residual / (
        torch.finfo(torch.float32).eps * n * matrix_scale
    )
    hard_fallback = scaled_residual > 140.0
    if bool(hard_fallback.any().item()):
        fallback_vectors, fallback_values = sub._lapack_even_safe_solver(
            local_data[hard_fallback].contiguous()
        )
        local_vectors[hard_fallback] = fallback_vectors
        local_values[hard_fallback] = fallback_values

    vectors = vectors.clone()
    values = values.clone()
    vectors[row_indices] = local_vectors
    values[row_indices] = local_values
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
    torch.set_float32_matmul_precision(previous)
    return vectors, values


@contextmanager
def repair_policy(rows: int):
    original = sub._lapack_even_guarded_fast
    try:
        sub._lapack_even_guarded_fast = (
            lambda data, **_: guarded_with_rows(data, rows)
        )
        yield
    finally:
        sub._lapack_even_guarded_fast = original


def timed(function, repeats=7, warmup=2):
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    last = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        last = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, last


def lapack_input(declared_seed: int):
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared_seed),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def main():
    actual = lapack_input(780001)
    for rows in (8, 16, 24, 32):
        with repair_policy(rows):
            median, samples, output = timed(lambda: sub.custom_kernel(actual))
        good, message = check_implementation(actual, output)
        print(
            f"rows={rows} median_ms={median:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )
    for declared_seed in (99173, 20260703, 314159, 8675309, 675891):
        matrix = lapack_input(declared_seed)
        for rows in (16, 24):
            with repair_policy(rows):
                output = sub.custom_kernel(matrix)
            good, message = check_implementation(matrix, output)
            print(
                f"seed={declared_seed} rows={rows} correct={good} {message}",
                flush=True,
            )


if __name__ == "__main__":
    main()
