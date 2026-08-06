"""Rank-256 truncation candidate for the homogeneous dense512 route."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def rank256(data: torch.Tensor, power_steps: int):
    batch, n, _ = data.shape
    rank = 256
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = data @ data[:, :, :rank]
        basis = sub.normalize_columns_(basis)
        for _ in range(1, power_steps):
            basis = data @ (data @ basis)
            basis = sub.normalize_columns_(basis)
        complete = sub.mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        top = complete[:, :, :rank]
        tail = complete[:, :, rank:]
        projected = top.mT @ data @ top
        top_values, rotation = sub._e208_dense1024_leaf_eigh(projected)
        top = top @ rotation
        vectors = torch.cat((top, tail), dim=-1)
        values = torch.cat(
            (
                top_values,
                torch.zeros((batch, n - rank), device=data.device),
            ),
            dim=-1,
        )
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values, order = values.sort(dim=-1)
        vectors = vectors.gather(
            2, order[:, None, :].expand(-1, n, -1)
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


def timed(function, repeats=12):
    function()
    torch.cuda.synchronize()
    samples = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )
    for name, function in (
        ("production", lambda: sub.custom_kernel(data)),
        ("rank256_p1", lambda: rank256(data, 1)),
        ("rank256_p2", lambda: rank256(data, 2)),
        ("rank256_p3", lambda: rank256(data, 3)),
    ):
        try:
            median, samples, output = timed(function)
            print(
                f"{name} median={median:.6f} samples={samples} "
                f"check={check_implementation(data, output)}",
                flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(f"{name} ERROR {type(error).__name__}: {error}", flush=True)


if __name__ == "__main__":
    main()
