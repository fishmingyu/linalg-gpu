"""Actual-seed mixed1024 native-band cluster/replay profile.

This is research-only: it never patches ``submission.py`` and launches only
on the default CUDA queue.  The purpose is to decide whether removing the
native B32 subgroup from the system-EVD remainder can improve the complete
mixed1024 parent.  A specialist must fit below the roughly 10 ms backend
saving, so reduction, tridiagonal solve, and reflector replay are measured
separately before any routing work.
"""

from __future__ import annotations

import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import prototype_exact1024 as exact
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)


def timed(function, repeats: int = 5, warmup: int = 1):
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
def solve_band(matrix: torch.Tensor, cluster_size: int, replay_cols: int):
    if cluster_size == 1:
        tridiagonal, reflectors = exact.band32_to_tridiagonal(matrix)
    else:
        tridiagonal, reflectors = exact.band32_to_tridiagonal_cluster(
            matrix, cluster_size=cluster_size
        )
    vectors, values = exact.tridiag_twisted(tridiagonal)
    vectors = exact.band32_backtransform_tiled(
        vectors,
        reflectors,
        cols=replay_cols,
        threads=128 if replay_cols == 4 else 256,
    )
    return vectors, values


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    expected = labels == ref._MIXED_PROFILES.index("band")
    inferred = sub.mixed_profile_masks(data)["band"]
    print(
        f"actual_seed={ACTUAL_SEED} expected_band={int(expected.sum())} "
        f"inferred_band={int(inferred.sum())} "
        f"mask_match={bool(torch.equal(expected, inferred))}",
        flush=True,
    )
    matrix = data[expected].contiguous()

    reductions = {}
    saved = {}
    for cluster_size in (1, 2, 4, 8, 16):
        function = (
            (lambda: exact.band32_to_tridiagonal(matrix))
            if cluster_size == 1
            else (
                lambda cluster_size=cluster_size:
                exact.band32_to_tridiagonal_cluster(
                    matrix, cluster_size=cluster_size
                )
            )
        )
        median, samples, output = timed(function)
        reductions[cluster_size] = median
        saved[cluster_size] = output
        print(
            f"reduce cluster={cluster_size} median_ms={median:.6f} "
            f"samples={samples}",
            flush=True,
        )

    fastest_cluster = min(reductions, key=reductions.get)
    tridiagonal, reflectors = saved[fastest_cluster]
    solve_ms, solve_samples, tri_output = timed(
        lambda: exact.tridiag_twisted(tridiagonal)
    )
    print(
        f"tridiag median_ms={solve_ms:.6f} samples={solve_samples}",
        flush=True,
    )
    tri_vectors, tri_values = tri_output

    replay = {}
    replay_outputs = {}
    for cols in (4, 8, 16, 32):
        median, samples, output = timed(
            lambda cols=cols: exact.band32_backtransform_tiled(
                tri_vectors,
                reflectors,
                cols=cols,
                threads=128 if cols == 4 else 256,
            )
        )
        replay[cols] = median
        replay_outputs[cols] = output
        print(
            f"replay cols={cols} median_ms={median:.6f} samples={samples}",
            flush=True,
        )

    fastest_cols = min(replay, key=replay.get)
    output = replay_outputs[fastest_cols], tri_values
    good, message = check_implementation(matrix, output)
    subtotal = reductions[fastest_cluster] + solve_ms + replay[fastest_cols]
    print(
        f"best cluster={fastest_cluster} cols={fastest_cols} "
        f"phase_subtotal_ms={subtotal:.6f} correct={good} {message}",
        flush=True,
    )

    full_ms, full_samples, full_output = timed(
        lambda: solve_band(matrix, fastest_cluster, fastest_cols)
    )
    full_good, full_message = check_implementation(matrix, full_output)
    print(
        f"full_parent_ms={full_ms:.6f} samples={full_samples} "
        f"correct={full_good} {full_message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
