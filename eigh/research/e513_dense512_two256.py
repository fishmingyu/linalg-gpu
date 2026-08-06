"""Dense512 magnitude split with a pooled pair of owned n256 leaves."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def two256(data: torch.Tensor, correction: bool = False):
    batch, n, _ = data.shape
    rank = 256
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = data @ data[:, :, :rank]
        basis = sub.normalize_columns_(basis)
        complete = sub.mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        low = complete[:, :, :rank]
        high = complete[:, :, rank:]
        low_product = data @ low
        high_product = data @ high
        children = torch.empty(
            (2 * batch, rank, rank), device=data.device
        )
        torch.bmm(low.mT, low_product, out=children[:batch])
        torch.bmm(high.mT, high_product, out=children[batch:])
        cross_block = low.mT @ high_product
        child_values, child_vectors = sub._e208_dense1024_leaf_eigh(
            children
        )
        low_child = child_vectors[:batch]
        high_child = child_vectors[batch:]
        low_vectors = low @ low_child
        high_vectors = high @ high_child
        low_values = child_values[:batch]
        high_values = child_values[batch:]
        if correction:
            cross = low_child.mT @ cross_block @ high_child
            denominator = high_values[:, None, :] - low_values[:, :, None]
            floor = torch.where(
                denominator >= 0.0,
                torch.full_like(denominator, 1.0e-7),
                torch.full_like(denominator, -1.0e-7),
            )
            denominator = torch.where(
                denominator.abs() >= 1.0e-7, denominator, floor
            )
            update = (cross / denominator).clamp(-0.05, 0.05)
            original_low, original_high = low_vectors, high_vectors
            low_vectors = original_low - original_high @ update.mT
            high_vectors = original_high + original_low @ update
        vectors = torch.cat((low_vectors, high_vectors), dim=-1)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = (vectors * (data @ vectors)).sum(dim=1)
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
        ("two256", lambda: two256(data, False)),
        ("two256_correction", lambda: two256(data, True)),
    ):
        median, samples, output = timed(function)
        print(
            f"{name} median={median:.6f} samples={samples} "
            f"check={check_implementation(data, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
