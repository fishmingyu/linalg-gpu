"""Paired parent A/B for old high-projector versus complete-QR spectrum."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NEW = sub._e211_mixed_spectrum512


@torch.no_grad()
def old_spectrum(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        ratio = 10.0 ** (2.0 / 511.0)
        energy = 0.01 * 0.01 * (ratio**512 - 1.0) / (ratio - 1.0)
        scale = data.square().sum(dim=(-2, -1)).sqrt() / (energy**0.5)
        sign = (data / (1.2 * scale[:, None, None])).to(torch.float16)
        for _ in range(19):
            square = sign @ sign
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        projector = 0.5 * (eye - sign.to(torch.float32))
        operator = projector @ projector
        operator = operator @ operator
        low_indices = operator.diagonal(dim1=-2, dim2=-1).topk(rank, dim=-1).indices
        low = operator.gather(
            2, low_indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
        low = sub._e084_cholesky_orthonormalize256(low, passes=1, ridge=1.0e-6)
        low = operator @ low
        low = sub._e084_cholesky_orthonormalize256(low, passes=1, ridge=1.0e-6)

        high_operator = eye - operator
        high_indices = high_operator.diagonal(dim1=-2, dim2=-1).topk(rank, dim=-1).indices
        high = high_operator.gather(
            2, high_indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
        high = sub._e084_cholesky_orthonormalize256(high, passes=1, ridge=1.0e-6)
        torch.set_float32_matmul_precision("highest")
        high -= low @ (low.mT @ high)
        high -= low @ (low.mT @ high)
        torch.set_float32_matmul_precision("high")
        high = sub._e084_cholesky_orthonormalize256(high, passes=1, ridge=1.0e-6)
        basis = torch.cat((low, high), dim=-1)
        transformed = basis.mT @ data @ basis
        leaves = torch.cat(
            (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
        ).contiguous()
        leaf_values, leaf_vectors = sub._e208_dense1024_leaf_eigh(leaves)
        vectors = torch.cat(
            (low @ leaf_vectors[:batch], high @ leaf_vectors[batch:]), dim=-1
        )
        torch.set_float32_matmul_precision("highest")
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
        values = (vectors * (data @ vectors)).sum(dim=1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def main() -> None:
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    functions = {"old": old_spectrum, "new": NEW}
    samples = {name: [] for name in functions}
    for function in functions.values():
        sub._e211_mixed_spectrum512 = function
        sub.custom_kernel(data)
    torch.cuda.synchronize()

    for repeat in range(20):
        order = ("old", "new") if repeat % 2 == 0 else ("new", "old")
        for name in order:
            sub._e211_mixed_spectrum512 = functions[name]
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = sub.custom_kernel(data)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            if repeat == 0:
                good, message = check_implementation(data, output)
                print(f"check {name} correct={good} {message}")
    sub._e211_mixed_spectrum512 = NEW
    for name, values in samples.items():
        print(
            f"{name:4s} median_ms={statistics.median(values):.6f} "
            f"mean_ms={statistics.fmean(values):.6f} samples={values}",
            flush=True,
        )


if __name__ == "__main__":
    main()
