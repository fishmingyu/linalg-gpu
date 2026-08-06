"""Retest direct rank-near prefix repair after deeper Sturm bisection."""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e300_exact1024_band32 import tridiag_solve
from research.e434_direct_prefix_repair import repair
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e439_sparse_wy1024_tiling import complete_replay
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


def timed(function, repeats=4):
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
def finalize(matrix, vectors, values, reflectors, panels):
    vectors = complete_replay(vectors, reflectors, 32, 2, 2)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    old = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    identity = torch.eye(1024, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    vectors = 0.5 * vectors @ (3.0 * identity - vectors.mT @ vectors)
    values = (vectors * (matrix @ vectors)).sum(1)
    values, order = values.sort(1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 1024, -1)
    )
    torch.set_float32_matmul_precision(old)
    return vectors, values


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770002)
    mixed = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    mask = (labels == 3) | (labels == 4)
    matrix = mixed[mask].contiguous()
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
    for steps in (36, 42, 48, 56):
        vectors, values = tridiag_solve(tridiagonal, steps=steps)
        for cycles, passes in ((1, 1), (1, 2), (2, 1), (2, 2)):
            function = lambda c=cycles, p=passes: repair(
                tridiagonal, vectors, values, 256, c, p
            )
            median, samples = timed(function)
            repaired = function()
            output = finalize(
                matrix,
                repaired[0],
                repaired[1],
                reflectors,
                panels,
            )
            print(
                f"steps={steps} cycles={cycles} cqr={passes} "
                f"repair_ms={median:.4f} samples={samples} "
                f"check={check_implementation(matrix, output)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
