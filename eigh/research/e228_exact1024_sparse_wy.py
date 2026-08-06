"""Sparse compact-WY replay and cluster16 profile for exact n1024.

The experiment first validates replay on the actual mixed native-band rows,
then measures the same phases on the complete heterogeneous batch.  It is
research-only and uses the default CUDA queue.
"""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research import prototype_exact1024 as exact
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ACTUAL_SEED = benchmark_input_seed(770002)


def timed(function, repeats=3, warmup=1):
    for _ in range(warmup):
        value = function()
        del value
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
def reduce_packed(matrix):
    return exact.band32_to_tridiagonal_packed_cluster(
        matrix, cluster_size=16
    )


@torch.no_grad()
def replay(vectors, reflectors, window, block_cols, warps):
    return exact.band32_backtransform_precomputed_wy_n1024_tuned(
        vectors,
        reflectors,
        precision_pattern=(True, True, True),
        window=window,
        block_cols=block_cols,
        num_warps=warps,
        packed_reflectors=True,
    )


@torch.no_grad()
def phase_profile(matrix, configs):
    reduce_ms, reduce_samples, reduced = timed(lambda: reduce_packed(matrix))
    tridiagonal, reflectors = reduced
    solve_ms, solve_samples, solved = timed(
        lambda: exact.tridiag_twisted(tridiagonal)
    )
    tri_vectors, tri_values = solved
    print(
        f"batch={matrix.shape[0]} reduce16_packed_ms={reduce_ms:.6f} "
        f"samples={reduce_samples}",
        flush=True,
    )
    print(
        f"batch={matrix.shape[0]} tridiag_ms={solve_ms:.6f} "
        f"samples={solve_samples}",
        flush=True,
    )
    rows = []
    for window, block_cols, warps in configs:
        replay_ms, replay_samples, vectors = timed(
            lambda window=window, block_cols=block_cols, warps=warps: replay(
                tri_vectors, reflectors, window, block_cols, warps
            )
        )
        row = (replay_ms, window, block_cols, warps, vectors)
        rows.append(row)
        print(
            f"batch={matrix.shape[0]} replay W={window} C={block_cols} "
            f"warps={warps} ms={replay_ms:.6f} samples={replay_samples}",
            flush=True,
        )
    return reduce_ms, solve_ms, tri_values, min(rows, key=lambda row: row[0])


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    band = labels == ref._MIXED_PROFILES.index("band")
    band_data = data[band].contiguous()
    configs = (
        (16, 32, 4),
        (16, 64, 8),
        (32, 32, 4),
        (32, 64, 8),
    )

    reduce_ms, solve_ms, values, best = phase_profile(band_data, configs)
    replay_ms, window, block_cols, warps, vectors = best
    good, message = check_implementation(band_data, (vectors, values))
    print(
        f"band11 best W={window} C={block_cols} warps={warps} "
        f"subtotal_ms={reduce_ms + solve_ms + replay_ms:.6f} "
        f"correct={good} {message}",
        flush=True,
    )

    # The complete mixed batch is the relevant occupancy/economics target.
    # Only profile the winning layout here to keep compilation and memory
    # pressure bounded.
    reduce_ms, solve_ms, values, best = phase_profile(
        data, ((window, block_cols, warps),)
    )
    replay_ms, window, block_cols, warps, vectors = best
    finite = bool(torch.isfinite(vectors).all() and torch.isfinite(values).all())
    print(
        f"whole60 B32_subtotal_ms={reduce_ms + solve_ms + replay_ms:.6f} "
        f"finite={finite}",
        flush=True,
    )
    good, message = check_implementation(data, (vectors, values))
    print(f"whole60_correct={good} {message}", flush=True)


if __name__ == "__main__":
    main()
