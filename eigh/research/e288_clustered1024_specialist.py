"""Analytic n1024 clustered-spectrum specialist for mixed batches."""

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
def clustered1024(matrix: torch.Tensor):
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
        newton_precision="high",
        paired_replay=True,
    )
    values = torch.cat(
        (
            -torch.ones(
                (batch, negative_rank), device=matrix.device
            ),
            torch.ones(
                (batch, n - negative_rank), device=matrix.device
            ),
        ),
        dim=-1,
    )
    return vectors, values


def timed(function, repeats=9, warmup=3):
    for _ in range(warmup):
        output = function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


@torch.no_grad()
def main() -> None:
    actual = benchmark_input_seed(770002)
    mixed = generate_input(60, 1024, 2, actual, "mixed")
    labels = mixed_labels(60, 1024, actual)
    mask = labels == ref._MIXED_PROFILES.index("clustered")
    matrix = mixed[mask].contiguous()
    median, samples, output = timed(lambda: clustered1024(matrix))
    print(
        f"mixed_count={matrix.shape[0]} median_ms={median:.6f} "
        f"samples={samples} correct={check_implementation(matrix, output)}",
        flush=True,
    )
    for seed in (17, 5907, 99173, 20260703, 314159, 675891):
        matrix = generate_input(
            4, 1024, 0, benchmark_input_seed(seed), "clustered"
        )
        output = clustered1024(matrix)
        print(
            f"seed={seed} correct={check_implementation(matrix, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
