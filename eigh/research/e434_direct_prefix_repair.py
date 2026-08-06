"""Repair clustered zero prefixes from their existing inverse-iteration span."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e299_band32_n1024_reduction import reduce
from research.e300_exact1024_band32 import tridiag_solve
from research.e301_sparse_wy1024 import sparse_replay
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


@torch.no_grad()
def repair(tridiagonal, vectors, values, rank: int, cycles: int, passes: int):
    basis = vectors[:, :, :rank].clone()
    outside = vectors[:, :, rank:]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    for _ in range(cycles):
        basis -= outside @ (outside.mT @ basis)
        basis = sub.cholesky_orthonormalize(
            basis,
            passes=passes,
            ridge=1.0e-4,
            final_ridge=1.0e-7,
            inverse_precision="highest",
            gram_precision="highest",
        )
    local_values = (basis * (tridiagonal @ basis)).sum(1)
    local_values, order = local_values.sort(1)
    basis = basis.gather(2, order[:, None, :].expand(-1, 1024, -1))
    output_vectors = vectors.clone()
    output_values = values.clone()
    output_vectors[:, :, :rank] = basis
    output_values[:, :rank] = local_values
    torch.set_float32_matmul_precision(previous)
    return output_vectors, output_values


@torch.no_grad()
def finalize(matrix, vectors, values, reflectors, panels):
    vectors = sparse_replay(vectors, reflectors)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    eye = torch.eye(1024, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    vectors = 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)
    values = (vectors * (matrix @ vectors)).sum(1)
    values, order = values.sort(1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 1024, -1)
    )
    torch.set_float32_matmul_precision(previous)
    return vectors, values


def timed(function, repeats=5):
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
    seed = benchmark_input_seed(770002)
    mixed = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    cases = (
        ("ranknear", (labels == 3) | (labels == 4), 256),
        ("psd", labels == ref._MIXED_PROFILES.index("psd"), 384),
    )
    for name, mask, rank in cases:
        matrix = mixed[mask].contiguous()
        band, panels = sub.dense_to_band32(
            matrix, precision="tf32x3", save_panels=True
        )
        tri, reflectors = reduce(band)
        vectors, values = tridiag_solve(tri, steps=30)
        for cycles, passes in ((1, 1), (1, 2), (2, 1), (2, 2)):
            function = lambda c=cycles, p=passes: repair(
                tri, vectors, values, rank, c, p
            )
            median, samples = timed(function)
            output = function()
            checked = finalize(
                matrix, output[0], output[1], reflectors, panels
            )
            print(
                name,
                cycles,
                passes,
                median,
                samples,
                check_implementation(matrix, checked),
                flush=True,
            )


if __name__ == "__main__":
    main()
