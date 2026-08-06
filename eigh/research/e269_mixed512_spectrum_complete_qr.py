"""Replace the separately iterated spectrum high range with complete QR."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def spectrum_candidate(data: torch.Tensor, low_policy: str):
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
        if low_policy == "both_cqr":
            low = sub._e084_cholesky_orthonormalize256(
                low, passes=1, ridge=1.0e-6
            )
        else:
            low = sub.normalize_columns_(low)
        low = operator @ low
        if low_policy in ("both_cqr", "final_cqr"):
            low = sub._e084_cholesky_orthonormalize256(
                low, passes=1, ridge=1.0e-6
            )
        else:
            low = sub.normalize_columns_(low)

        basis = sub.mixed_qr_active(low.contiguous(), complete=True, module=None)
        low, high = basis[:, :, :rank], basis[:, :, rank:]
        transformed = basis.mT @ data @ basis
        leaves = torch.cat(
            (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
        ).contiguous()
        leaf_values, leaf_vectors = sub._e208_dense1024_leaf_eigh(leaves)
        vectors = torch.cat(
            (
                low @ leaf_vectors[:batch],
                high @ leaf_vectors[batch:],
            ),
            dim=-1,
        )
        torch.set_float32_matmul_precision("highest")
        vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
        values = (vectors * (data @ vectors)).sum(dim=1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def policy(low_policy: str | None):
    original = sub._e211_mixed_spectrum512
    if low_policy is not None:
        sub._e211_mixed_spectrum512 = (
            lambda data: spectrum_candidate(data, low_policy)
        )
    try:
        yield
    finally:
        sub._e211_mixed_spectrum512 = original


def timed(function, repeats=9, warmup=2):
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


@torch.no_grad()
def main() -> None:
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    spectrum = data[sub.mixed_profile_masks(data)["spectrum"]].contiguous()
    passing = []
    configs = (("baseline", None), ("both_cqr", "both_cqr"),
               ("final_cqr", "final_cqr"), ("normalize", "normalize"))
    for name, low_policy in configs:
        with policy(low_policy):
            function = (
                (lambda: sub._e211_mixed_spectrum512(spectrum))
                if low_policy is None
                else (lambda low_policy=low_policy: spectrum_candidate(spectrum, low_policy))
            )
            ms, samples, output = timed(function)
        good, message = check_implementation(spectrum, output)
        print(
            f"subgroup={name:9s} median_ms={ms:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )
        if good and low_policy is not None:
            passing.append((ms, low_policy))

    if passing:
        _, best = min(passing)
        for name, selected in (("baseline", None), ("candidate", best)):
            with policy(selected):
                ms, samples, output = timed(lambda: sub.custom_kernel(data), repeats=7)
            good, message = check_implementation(data, output)
            print(
                f"parent={name:9s} policy={selected} median_ms={ms:.6f} "
                f"samples={samples} correct={good} {message}",
                flush=True,
            )


if __name__ == "__main__":
    main()
