"""Purified two-cluster n1024 eigensolver with a conditioned negative basis."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


@torch.no_grad()
def clustered1024(
    matrix: torch.Tensor, *, purification_steps: int, cqr_passes: int
):
    batch, n, _ = matrix.shape
    negative_rank = n // 3
    padded_rank = 384
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    projector = 0.5 * (eye - matrix)
    leverage = projector.diagonal(dim1=-2, dim2=-1)
    indices = leverage.topk(negative_rank, dim=-1).indices
    low = projector.gather(
        2, indices[:, None, :].expand(-1, n, -1)
    ).contiguous()
    for _ in range(purification_steps):
        low = projector @ low
    low = sub.cholesky_orthonormalize(
        low,
        passes=cqr_passes,
        ridge=1.0e-5,
        final_ridge=1.0e-7,
        inverse_precision="highest",
        gram_precision="highest",
    )
    seed = torch.empty(
        (batch, n, padded_rank), device=matrix.device, dtype=torch.float32
    )
    seed[:, :, :negative_rank] = low
    seed[:, :, negative_rank:] = eye[:, :, negative_rank:padded_rank]
    vectors = sub.compact_wy_orthogonalize_1024x384(
        None,
        seed,
        complete=True,
        newton_steps=1,
        newton_precision="highest",
        paired_replay=True,
    )
    values = (vectors * (matrix @ vectors)).sum(1)
    values, order = values.sort(1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
    return vectors, values


def timed(fn, repeats=6):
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
    mixed = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    matrix = mixed[labels == 6].contiguous()
    for purification_steps, cqr_passes in ((0, 1), (1, 1), (1, 2), (2, 1)):
        fn = lambda p=purification_steps, c=cqr_passes: clustered1024(
            matrix, purification_steps=p, cqr_passes=c
        )
        median, samples = timed(fn)
        output = fn()
        print(
            f"purify={purification_steps} cqr={cqr_passes} "
            f"median={median:.4f} samples={samples} "
            f"check={check_implementation(matrix, output)}"
        )


if __name__ == "__main__":
    main()
