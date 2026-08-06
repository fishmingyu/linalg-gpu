"""Tile/warp sweep for the n1024 sparse compact-WY replay.

E438 showed that the production-shaped 64-column/8-warp replay uses 255
registers per thread and reaches only 12.5% occupancy.  This experiment keeps
the math and factor construction fixed while varying the independent output
column tile.  It reports both the isolated clone+replay phase and the complete
factor-build+clone+replay operation used by an exact parent.
"""

from __future__ import annotations

import statistics

import torch

from research.e301_sparse_wy1024 import build_factors, replay_kernel
from research.e300_exact1024_band32 import tridiag_solve
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e437_exact1024_cluster4 import exact35
import submission as sub
from utils import clear_l2_cache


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


def make_factors(reflectors: torch.Tensor, warps: int):
    batch = reflectors.shape[0]
    factors = torch.empty(
        (batch, 32, 32, 32, 32),
        device=reflectors.device,
        dtype=torch.float32,
    )
    build_factors[(batch, 32, 32)](
        reflectors, factors, num_warps=warps, num_stages=1
    )
    return factors


def apply_replay(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    factors: torch.Tensor,
    block_cols: int,
    warps: int,
):
    batch = vectors.shape[0]
    output = vectors.clone()
    replay_kernel[(batch, (1024 + block_cols - 1) // block_cols)](
        output,
        reflectors,
        factors,
        block_cols=block_cols,
        num_warps=warps,
        num_stages=1,
    )
    return output


def complete_replay(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    block_cols: int,
    replay_warps: int,
    factor_warps: int,
):
    factors = make_factors(reflectors, factor_warps)
    return apply_replay(
        vectors, reflectors, factors, block_cols, replay_warps
    )


@torch.no_grad()
def main():
    matrix = exact35()
    band, _ = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=False
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
    vectors, _ = tridiag_solve(tridiagonal)

    factor_results = {}
    for warps in (2, 4, 8):
        function = lambda w=warps: make_factors(reflectors, w)
        median, samples = timed(function)
        factor_results[warps] = median
        print(
            f"factor_warps={warps} median={median:.4f} samples={samples}",
            flush=True,
        )

    factor_warps = min(factor_results, key=factor_results.get)
    factors = make_factors(reflectors, factor_warps)
    reference = apply_replay(vectors, reflectors, factors, 64, 8)
    configurations = (
        (16, 2),
        (16, 4),
        (16, 8),
        (32, 2),
        (32, 4),
        (32, 8),
        (64, 2),
        (64, 4),
        (64, 8),
        (128, 4),
        (128, 8),
    )
    ranked = []
    for block_cols, warps in configurations:
        try:
            function = lambda c=block_cols, w=warps: apply_replay(
                vectors, reflectors, factors, c, w
            )
            median, samples = timed(function)
            output = function()
            difference = float((output - reference).abs().amax())
            ranked.append((median, block_cols, warps))
            print(
                f"tile={block_cols:3d} warps={warps} "
                f"clone_replay={median:.4f} samples={samples} "
                f"maxdiff={difference:.3g}",
                flush=True,
            )
        except Exception as error:
            print(
                f"tile={block_cols:3d} warps={warps} "
                f"ERROR {type(error).__name__}: {error}",
                flush=True,
            )

    for _, block_cols, replay_warps in sorted(ranked)[:4]:
        function = lambda c=block_cols, w=replay_warps: complete_replay(
            vectors, reflectors, c, w, factor_warps
        )
        median, samples = timed(function)
        print(
            f"complete tile={block_cols:3d} replay_warps={replay_warps} "
            f"factor_warps={factor_warps} median={median:.4f} "
            f"samples={samples}",
            flush=True,
        )


if __name__ == "__main__":
    main()
