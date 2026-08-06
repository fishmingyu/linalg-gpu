"""Scale the n512 dual-block warp-specialized chase to exact n1024."""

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


def timed(function, repeats=5, warmup=1):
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
def replay(vectors, reflectors, window=32, block_cols=64, warps=8):
    return exact.band_backtransform_precomputed_wy_n1024_tuned(
        vectors,
        reflectors,
        bandwidth=32,
        max_blocks=32,
        precision_pattern=(True, True, True),
        window=window,
        block_cols=block_cols,
        num_warps=warps,
    )


@torch.no_grad()
def profile_one(name, matrix, panels=None):
    variants = (
        ("serial", lambda: exact.band32_to_tridiagonal_cluster(matrix, cluster_size=8)),
        ("dual", lambda: exact.band32_to_tridiagonal_dual_cluster8(matrix)),
    )
    outputs = []
    for variant, function in variants:
        reduce_ms, reduce_samples, reduced = timed(function)
        outputs.append((reduce_ms, variant, reduced))
        print(
            f"{name} {variant} reduce_ms={reduce_ms:.6f} samples={reduce_samples}",
            flush=True,
        )
    reduce_ms, variant, (tri, reflectors) = min(outputs)
    tri_ms, tri_samples, solved = timed(lambda: exact.tridiag_twisted(tri))
    tri_vectors, values = solved
    replay_rows = []
    for window in (16, 32):
        replay_ms, replay_samples, vectors = timed(
            lambda window=window: replay(tri_vectors, reflectors, window=window)
        )
        replay_rows.append((replay_ms, window, vectors))
        print(
            f"{name} replay W={window} ms={replay_ms:.6f} samples={replay_samples}",
            flush=True,
        )
    replay_ms, window, vectors = min(replay_rows)
    back_ms = 0.0
    if panels is not None:
        back_ms, back_samples, vectors = timed(
            lambda: sub.dense_panel_backtransform_fused(vectors.clone(), panels)
        )
        print(f"{name} dense_back_ms={back_ms:.6f} samples={back_samples}")
    good, message = check_implementation(matrix if panels is None else DATA, (vectors, values))
    print(
        f"{name} best={variant} W={window} tri_ms={tri_ms:.6f} "
        f"tri_samples={tri_samples} subtotal_ms={reduce_ms + tri_ms + replay_ms + back_ms:.6f} "
        f"correct={good} {message}",
        flush=True,
    )


DATA = None


@torch.no_grad()
def main() -> None:
    global DATA
    seed = benchmark_input_seed(770002)
    DATA = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    band_mask = labels == ref._MIXED_PROFILES.index("band")
    profile_one("native_band11", DATA[band_mask].contiguous())

    dense_ms, dense_samples, output = timed(
        lambda: sub.dense_to_band32(DATA, precision="tf32x3", save_panels=True),
        repeats=3,
    )
    band, panels = output
    print(f"whole dense_to_band_ms={dense_ms:.6f} samples={dense_samples}")
    profile_one("whole60", band, panels=panels)


if __name__ == "__main__":
    main()
