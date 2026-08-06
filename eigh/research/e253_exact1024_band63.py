"""Profile a 63-row bulge chase for the shared exact1024 core."""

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
def replay(vectors, reflectors, window, block_cols, warps):
    return exact.band_backtransform_precomputed_wy_n1024_tuned(
        vectors,
        reflectors,
        bandwidth=63,
        max_blocks=17,
        precision_pattern=(True, True, True),
        window=window,
        block_cols=block_cols,
        num_warps=warps,
    )


@torch.no_grad()
def main() -> None:
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    band_mask = labels == ref._MIXED_PROFILES.index("band")
    band_data = data[band_mask].contiguous()

    # First establish that the wider chase remains an exact transformation
    # on the native B32 subgroup before paying for dense first-stage panels.
    for cluster in (8, 16):
        ms, samples, reduced = timed(
            lambda cluster=cluster: exact.band63_to_tridiagonal_cluster(
                band_data, cluster_size=cluster
            )
        )
        tri, reflectors = reduced
        solve_ms, _, solved = timed(lambda: exact.tridiag_twisted(tri))
        tri_vectors, values = solved
        replay_ms, _, vectors = timed(
            lambda: replay(tri_vectors, reflectors, 32, 64, 8)
        )
        good, message = check_implementation(band_data, (vectors, values))
        print(
            f"native_band cluster={cluster} reduce_ms={ms:.6f} "
            f"samples={samples} tri_ms={solve_ms:.6f} "
            f"replay_ms={replay_ms:.6f} subtotal={ms + solve_ms + replay_ms:.6f} "
            f"correct={good} {message}",
            flush=True,
        )

    dense_ms, dense_samples, dense_output = timed(
        lambda: sub.dense_to_band32(
            data, precision="tf32x3", save_panels=True
        )
    )
    band, panels = dense_output
    print(f"whole dense_to_band_ms={dense_ms:.6f} samples={dense_samples}")

    reductions = []
    for cluster in (8, 16):
        ms, samples, reduced = timed(
            lambda cluster=cluster: exact.band63_to_tridiagonal_cluster(
                band, cluster_size=cluster
            )
        )
        reductions.append((ms, cluster, reduced))
        print(
            f"whole reduce cluster={cluster} ms={ms:.6f} samples={samples}",
            flush=True,
        )
    reduce_ms, cluster, (tri, reflectors) = min(reductions)
    tri_ms, tri_samples, solved = timed(lambda: exact.tridiag_twisted(tri))
    tri_vectors, values = solved
    print(f"whole tridiag_ms={tri_ms:.6f} samples={tri_samples}")

    replay_rows = []
    for window, block_cols, warps in ((16, 64, 8), (32, 64, 8)):
        ms, samples, vectors = timed(
            lambda window=window, block_cols=block_cols, warps=warps: replay(
                tri_vectors, reflectors, window, block_cols, warps
            )
        )
        replay_rows.append((ms, window, block_cols, warps, vectors))
        print(
            f"whole replay W={window} C={block_cols} warps={warps} "
            f"ms={ms:.6f} samples={samples}",
            flush=True,
        )
    replay_ms, window, block_cols, warps, vectors = min(replay_rows)
    dense_back_ms, dense_back_samples, final_vectors = timed(
        lambda: sub.dense_panel_backtransform_fused(
            vectors.clone(), panels
        )
    )
    good, message = check_implementation(data, (final_vectors, values))
    total = dense_ms + reduce_ms + tri_ms + replay_ms + dense_back_ms
    print(
        f"whole best cluster={cluster} W={window} C={block_cols} "
        f"dense_back_ms={dense_back_ms:.6f} samples={dense_back_samples} "
        f"phase_total_ms={total:.6f} correct={good} {message}",
        flush=True,
    )


if __name__ == "__main__":
    main()
