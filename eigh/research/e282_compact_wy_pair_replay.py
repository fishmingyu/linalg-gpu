"""Replay n1024 compact-WY Q with two V192/T192 pair nodes."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def paired_compact_wy(
    module,
    matrix: torch.Tensor,
    *,
    complete: bool = False,
    newton_steps: int = 2,
    newton_precision: str = "highest",
):
    batch = matrix.shape[0]
    active_cols = matrix.shape[-1]
    if active_cols != 384:
        return sub.__dict__["_e282_original_compact_wy"](
            module,
            matrix,
            complete=complete,
            newton_steps=newton_steps,
            newton_precision=newton_precision,
        )
    h = torch.empty((batch, 1024, 1024), device=matrix.device)
    h[:, :, :active_cols] = matrix
    tau = torch.empty((batch, 1024), device=matrix.device)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    first = sub._factor_pair(module, h, tau, 0, 0, active_cols)
    second = sub._factor_pair(module, h, tau, 2, 192, active_cols)

    width = 1024 if complete else active_cols
    result = torch.eye(1024, device=matrix.device)[:, :width]
    result = result.expand(batch, -1, -1).clone()
    # _factor_pair constructs T192 for H_right H_left.  Q needs the reverse
    # transpose action, exactly I - V T192^T V^T.
    nodes = ((0, first[0], first[1]), (192, second[0], second[1]))
    for offset, reflector, triangular in reversed(nodes):
        active = result[:, offset:, :]
        active -= reflector @ (
            triangular.mT @ (reflector.mT @ active)
        )

    torch.set_float32_matmul_precision(newton_precision)
    eye = torch.eye(width, device=matrix.device).expand(batch, -1, -1)
    for _ in range(newton_steps):
        result = 0.5 * result @ (3.0 * eye - result.mT @ result)
    torch.set_float32_matmul_precision(previous)
    return result


@contextmanager
def patched():
    original = sub.compact_wy_orthogonalize_1024x384
    sub._e282_original_compact_wy = original
    sub.compact_wy_orthogonalize_1024x384 = paired_compact_wy
    try:
        yield
    finally:
        sub.compact_wy_orthogonalize_1024x384 = original
        del sub._e282_original_compact_wy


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
    matrix = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    baseline, baseline_samples, baseline_output = timed(
        lambda: sub.custom_kernel(matrix)
    )
    with patched():
        candidate, candidate_samples, candidate_output = timed(
            lambda: sub.custom_kernel(matrix)
        )
    print(
        f"baseline_ms={baseline:.6f} samples={baseline_samples} "
        f"correct={check_implementation(matrix, baseline_output)}",
        flush=True,
    )
    print(
        f"candidate_ms={candidate:.6f} speedup={baseline/candidate:.4f} "
        f"samples={candidate_samples} "
        f"correct={check_implementation(matrix, candidate_output)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
