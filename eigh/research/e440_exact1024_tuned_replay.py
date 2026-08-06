"""Complete n1024 B32 exact prototype with cluster4 chase and tuned replay."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation
from research.e300_exact1024_band32 import tridiag_solve
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e437_exact1024_cluster4 import exact35
from research.e439_sparse_wy1024_tiling import complete_replay
from utils import clear_l2_cache


@torch.no_grad()
def exact(matrix: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
    vectors, values = tridiag_solve(tridiagonal)
    vectors = complete_replay(
        vectors,
        reflectors,
        block_cols=32,
        replay_warps=2,
        factor_warps=2,
    )
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


def timed(function, repeats=7):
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
    matrix = exact35()
    median, samples = timed(lambda: exact(matrix))
    output = exact(matrix)
    print(
        median,
        samples,
        check_implementation(matrix, output),
        flush=True,
    )


if __name__ == "__main__":
    main()
