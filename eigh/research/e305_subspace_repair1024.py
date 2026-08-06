"""Rebuild rank-deficient tridiagonal eigenspaces from reliable complements."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e288_clustered1024_specialist import clustered1024
from research.e299_band32_n1024_reduction import reduce
from research.e300_exact1024_band32 import tridiag_solve
from research.e301_sparse_wy1024 import sparse_replay
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


@torch.no_grad()
def orthogonalize(matrix: torch.Tensor, rank: int):
    if rank == 256:
        return sub._e084_cholesky_orthonormalize256(
            matrix,
            passes=2,
            ridge=1.0e-4,
            final_ridge=1.0e-7,
            gram_precision="highest",
        )
    if rank == 512:
        return sub._e084_cholesky_orthonormalize512(
            matrix,
            passes=2,
            ridge=1.0e-4,
            final_ridge=1.0e-7,
            gram_precision="highest",
        )
    return sub.cholesky_orthonormalize(
        matrix,
        passes=2,
        ridge=1.0e-4,
        final_ridge=1.0e-7,
        inverse_precision="highest",
        gram_precision="highest",
    )


@torch.no_grad()
def repair_range(
    tridiagonal: torch.Tensor,
    vectors: torch.Tensor,
    values: torch.Tensor,
    start: int,
    rank: int,
):
    end = start + rank
    outside = torch.cat((vectors[:, :, :start], vectors[:, :, end:]), dim=2)
    basis = torch.empty(
        (vectors.shape[0], 1024, rank),
        device=vectors.device,
        dtype=torch.float32,
    )
    sub._e095_rademacher128_kernel[(triton.cdiv(basis.numel(), 256),)](
        basis, total=basis.numel(), num_warps=8, num_stages=1
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    for _ in range(2):
        basis = basis - outside @ (outside.mT @ basis)
        basis = orthogonalize(basis, rank)
    # A final projection suppresses the residual overlap introduced by the
    # condition-limited first CQR pass; the last factorization restores norms.
    basis = basis - outside @ (outside.mT @ basis)
    basis = orthogonalize(basis, rank)
    local_values = (basis * (tridiagonal @ basis)).sum(1)
    local_values, order = local_values.sort(1)
    basis = basis.gather(2, order[:, None, :].expand(-1, 1024, -1))
    output_vectors = vectors.clone()
    output_values = values.clone()
    output_vectors[:, :, start:end] = basis
    output_values[:, start:end] = local_values
    torch.set_float32_matmul_precision(previous)
    return output_vectors, output_values


# Imported late in the source above only to keep the mathematical body easy
# to read; this remains a single default-queue Triton launch.
import triton


@torch.no_grad()
def exact_noncluster(matrix: torch.Tensor, labels: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band)
    vectors, values = tridiag_solve(tridiagonal, steps=30)

    repair_specs = (
        ((labels == 3) | (labels == 4), 0, 256),
        (labels == 2, 0, 384),
        (labels == 8, 256, 512),
    )
    repaired_vectors = torch.empty_like(vectors)
    repaired_values = torch.empty_like(values)
    untouched = torch.ones(labels.shape, device=labels.device, dtype=torch.bool)
    for mask, start, rank in repair_specs:
        if bool(mask.any()):
            local_q, local_l = repair_range(
                tridiagonal[mask].contiguous(),
                vectors[mask].contiguous(),
                values[mask].contiguous(),
                start,
                rank,
            )
            repaired_vectors[mask] = local_q
            repaired_values[mask] = local_l
            untouched &= ~mask
    repaired_vectors[untouched] = vectors[untouched]
    repaired_values[untouched] = values[untouched]
    vectors = sparse_replay(repaired_vectors, reflectors)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, repaired_values


def timed(fn, repeats=4):
    fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = fn()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    selected = ~((labels == 0) | (labels == 5))
    matrix = data[selected].contiguous()
    selected_labels = labels[selected]
    clustered = selected_labels == 6
    ordinary = ~clustered

    def candidate():
        vectors = torch.empty_like(matrix)
        values = torch.empty(matrix.shape[:-1], device=matrix.device)
        vectors[ordinary], values[ordinary] = exact_noncluster(
            matrix[ordinary].contiguous(), selected_labels[ordinary]
        )
        vectors[clustered], values[clustered] = clustered1024(
            matrix[clustered].contiguous()
        )
        return vectors, values

    median, samples = timed(candidate)
    output = candidate()
    good, message = check_implementation(matrix, output)
    print(
        f"batch={matrix.shape[0]} exact_noncluster={int(ordinary.sum())} "
        f"clustered={int(clustered.sum())} median={median:.4f} "
        f"samples={samples} check={good} {message}"
    )
    for index, profile in enumerate(ref._MIXED_PROFILES):
        group = selected_labels == index
        if bool(group.any()):
            local = (output[0][group], output[1][group])
            print(f"  {profile:10s}: {check_implementation(matrix[group], local)}")


if __name__ == "__main__":
    main()
