"""Tune sparse-WY replay tiles for the actual mixed512 band subgroup."""

from __future__ import annotations

from contextlib import contextmanager
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import prototype_exact1024 as proto
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def timed(function, repeats=11, warmup=2):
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


def replay(vectors, reflectors, window, block_cols, warps):
    return proto.band32_backtransform_precomputed_wy_n512_tuned(
        vectors,
        reflectors,
        precision_pattern=(True, True, True),
        window=window,
        block_cols=block_cols,
        num_warps=warps,
    )


@contextmanager
def replay_policy(config):
    original = sub._e243_band32_sparse_wy_replay
    if config is not None:
        window, block_cols, warps = config
        sub._e243_band32_sparse_wy_replay = (
            lambda vectors, reflectors: replay(
                vectors, reflectors, window, block_cols, warps
            )
        )
    try:
        yield
    finally:
        sub._e243_band32_sparse_wy_replay = original


@torch.no_grad()
def main() -> None:
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    tri, reflectors = sub._e214_band32_to_tridiagonal_n512(band)
    count = band.shape[0]
    vectors = torch.empty_like(band)
    values = torch.empty((count, 512), device=band.device)
    workspace = torch.empty_like(band)
    sub._e187_mixed_tridiag24_kernel().launch(
        (count, 1, 1), (512, 1, 1), (tri, vectors, values, workspace)
    )
    vectors = sub._band16_repair_twisted512(vectors, values, gap=1.0e-4)

    rows = []
    base_ms, base_samples, base_output = timed(
        lambda: sub._e243_band32_sparse_wy_replay(vectors, reflectors)
    )
    rows.append((base_ms, None, base_output))
    print(f"config=production median_ms={base_ms:.6f} samples={base_samples}")
    for config in ((16, 32, 4), (16, 64, 8), (32, 32, 4), (32, 64, 8)):
        ms, samples, output = timed(
            lambda config=config: replay(vectors, reflectors, *config)
        )
        rows.append((ms, config, output))
        print(f"config={config} median_ms={ms:.6f} samples={samples}")

    for ms, config, output in sorted(rows)[:3]:
        good, message = check_implementation(band, (output, values))
        print(f"check config={config} ms={ms:.6f} correct={good} {message}")

    best_ms, best_config, _ = min(rows)
    if best_config is not None and best_ms < 0.98 * base_ms:
        for name, config in (("baseline", None), ("candidate", best_config)):
            with replay_policy(config):
                ms, samples, output = timed(lambda: sub.custom_kernel(data), repeats=7)
            good, message = check_implementation(data, output)
            print(
                f"parent={name} config={config} median_ms={ms:.6f} "
                f"samples={samples} correct={good} {message}",
                flush=True,
            )


if __name__ == "__main__":
    main()
