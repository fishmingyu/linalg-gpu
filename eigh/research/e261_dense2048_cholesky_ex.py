"""Avoid host-visible error checks in the guarded dense2048 root CQR."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def cqr_ex(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    inverse_precision = kwargs.get("inverse_precision", "highest")
    gram_precision = kwargs.get("gram_precision", "high")
    result = matrix
    batch, _, rank = result.shape
    eye = torch.eye(rank, device=result.device).expand(batch, -1, -1)
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        shifted = gram + pass_ridge * scale[:, None, None] * eye
        lower, _ = torch.linalg.cholesky_ex(shifted, check_errors=False)
        result = sub.block_inverse_triangular_solve(
            result, lower, precision=inverse_precision
        )
    return result


def orthogonalizer(use_ex: bool):
    def apply(matrix: torch.Tensor, **kwargs):
        rank = matrix.shape[-1]
        if rank == 1024:
            if use_ex:
                kwargs["gram_precision"] = "high"
                return cqr_ex(matrix, **kwargs)
            return sub.cholesky_orthonormalize(
                matrix, gram_precision="high", **kwargs
            )
        if rank == 512:
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return apply


@torch.no_grad()
def solve(data, use_ex):
    return sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=8,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=8,
        child_lanczos_steps=3,
        newton_steps=1,
        rayleigh_values=True,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalizer(use_ex),
        leaf_solver=sub._large_dense_owned_exact512_no_repair,
    )


def timed(function, repeats=11, warmup=3):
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
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    rows = []
    for name, use_ex in (("baseline", False), ("cholesky_ex", True)):
        median, samples, output = timed(lambda use_ex=use_ex: solve(data, use_ex))
        good, message = check_implementation(data, output)
        rows.append((median, name, good))
        print(
            f"config={name:12s} median_ms={median:.6f} samples={samples} "
            f"correct={good} {message}",
            flush=True,
        )

    baseline = rows[0][0]
    candidate = rows[1]
    if candidate[2] and candidate[0] < 0.98 * baseline:
        failures = 0
        for index in range(24):
            seed = benchmark_input_seed(224466 + 7919 * index)
            matrix = generate_input(8, 2048, 1, seed, "dense")
            output = solve(matrix, True)
            good, message = check_implementation(matrix, output)
            print(f"fuzz seed={seed} correct={good} {message}", flush=True)
            failures += int(not good)
        print(f"fuzz_summary failures={failures}/24")


if __name__ == "__main__":
    main()
