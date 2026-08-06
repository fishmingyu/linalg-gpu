"""Replace only well-conditioned late root CQR1024 calls with polar steps."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL = sub.cholesky_orthonormalize


@torch.no_grad()
def polar(matrix: torch.Tensor, steps: int):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    identity = torch.eye(matrix.shape[-1], device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    result = matrix
    for _ in range(steps):
        gram = result.mT @ result
        result = 0.5 * result @ (3.0 * identity - gram)
    torch.set_float32_matmul_precision(previous)
    return result


@contextmanager
def policy(late_steps):
    root_call = 0

    def wrapped(matrix: torch.Tensor, *args, **kwargs):
        nonlocal root_call
        if matrix.shape[1:] == (2048, 1024):
            call = root_call
            root_call += 1
            steps = late_steps[call] if call < len(late_steps) else 0
            if steps:
                return polar(matrix, steps)
        return ORIGINAL(matrix, *args, **kwargs)

    sub.cholesky_orthonormalize = wrapped
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL


@torch.no_grad()
def call(data: torch.Tensor, steps):
    if steps is None:
        return sub.custom_kernel(data)
    with policy(steps):
        return sub.custom_kernel(data)


def timed(function, repeats=9):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    configs = (
        ("production", None),
        ("last_p1", (0, 0, 1)),
        ("late_p1", (0, 1, 1)),
        ("late_p2", (0, 2, 2)),
        ("middle_p2", (0, 2, 0)),
    )
    for name, steps in configs:
        try:
            median, samples = timed(lambda s=steps: call(data, s))
            output = call(data, steps)
            print(
                f"{name} median={median:.4f} samples={samples} "
                f"check={check_implementation(data, output)}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(f"{name} ERROR {type(error).__name__}: {error}", flush=True)


if __name__ == "__main__":
    main()
