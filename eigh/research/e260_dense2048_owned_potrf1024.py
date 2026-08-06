"""Assemble an owned n1024 POTRF from the promoted n256 kernels."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def owned_potrf1024(gram: torch.Tensor, ridge: float) -> torch.Tensor:
    batch = gram.shape[0]
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    blocks = [[None for _ in range(4)] for _ in range(4)]
    lower = torch.zeros_like(gram)
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        for column in range(4):
            begin = column * 256
            end = begin + 256
            diagonal = gram[:, begin:end, begin:end].contiguous()
            for previous in range(column):
                factor = blocks[column][previous]
                diagonal = torch.baddbmm(
                    diagonal, factor, factor.mT, beta=1.0, alpha=-1.0
                )
            diagonal_factor = sub._e084_potrf256_strided(
                diagonal,
                scale,
                leading_dimension=256,
                row_offset=0,
                column_offset=0,
                ridge=ridge,
            )
            blocks[column][column] = diagonal_factor
            lower[:, begin:end, begin:end] = diagonal_factor

            for row in range(column + 1, 4):
                row_begin = row * 256
                row_end = row_begin + 256
                cross = gram[:, row_begin:row_end, begin:end].contiguous()
                for previous in range(column):
                    cross = torch.baddbmm(
                        cross,
                        blocks[row][previous],
                        blocks[column][previous].mT,
                        beta=1.0,
                        alpha=-1.0,
                    )
                factor = sub._e084_trsm256_simt_strided(
                    cross,
                    diagonal_factor,
                    source_rows=256,
                    source_columns=256,
                    row_offset=0,
                    column_offset=0,
                    rows=256,
                )
                blocks[row][column] = factor
                lower[:, row_begin:row_end, begin:end] = factor
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    return lower


def orthogonalizer(use_owned: bool):
    def apply(matrix: torch.Tensor, **kwargs):
        rank = matrix.shape[-1]
        if rank == 1024 and use_owned:
            passes = int(kwargs.get("passes", 2))
            ridge = float(kwargs.get("ridge", 1.0e-5))
            final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
            inverse_precision = kwargs.get("inverse_precision", "highest")
            result = matrix
            for pass_index in range(passes):
                previous = torch.get_float32_matmul_precision()
                torch.set_float32_matmul_precision("high")
                gram = result.mT @ result
                torch.set_float32_matmul_precision(previous)
                pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
                lower = owned_potrf1024(gram, max(pass_ridge, 1.0e-5))
                result = sub._owned_right_solve1024(result, lower)
            return result
        if rank == 1024:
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
def solve(data, use_owned):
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
        orthogonalize_fn=orthogonalizer(use_owned),
        leaf_solver=sub._large_dense_owned_exact512_no_repair,
    )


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


@torch.no_grad()
def main() -> None:
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    results = []
    for name, use_owned in (("baseline", False), ("owned", True)):
        try:
            median, samples, output = timed(
                lambda use_owned=use_owned: solve(data, use_owned)
            )
            good, message = check_implementation(data, output)
            print(
                f"config={name:8s} median_ms={median:.6f} samples={samples} "
                f"correct={good} {message}",
                flush=True,
            )
            results.append((median, name, good))
        except Exception as error:
            print(f"config={name:8s} error={type(error).__name__}: {error}")

    baseline = next(row[0] for row in results if row[1] == "baseline")
    owned = next(row for row in results if row[1] == "owned")
    if owned[2] and owned[0] < 0.98 * baseline:
        failures = 0
        for index in range(12):
            seed = benchmark_input_seed(224466 + 7919 * index)
            matrix = generate_input(8, 2048, 1, seed, "dense")
            output = solve(matrix, True)
            good, message = check_implementation(matrix, output)
            print(
                f"fuzz seed={seed} correct={good} {message}", flush=True
            )
            failures += int(not good)
        print(f"fuzz_summary failures={failures}/12")


if __name__ == "__main__":
    main()
