"""Evaluate a cheaper deterministic spectral-participation route gate."""

from __future__ import annotations

import argparse
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


CASES = (
    ("geometric", 0, "lapack_dense_geometric_spectrum"),
    ("spectrum4", 4, "spectrum"),
    ("clustered", 0, "clustered"),
    ("rankdef", 0, "rankdef"),
    ("nearrank", 0, "nearrank"),
    ("dense1", 1, "dense"),
    ("dense2", 2, "dense"),
    ("lapack_cluster", 0, "lapack_dense_clustered_spectrum"),
    ("lapack_even_hi", 0, "lapack_dense_even_high_magnitude"),
    ("lapack_even_lo", 0, "lapack_dense_even_low_magnitude"),
    ("lapack_random", 0, "lapack_random_symmetric"),
    ("lapack_random_hi", 0, "lapack_random_symmetric_high_magnitude"),
    ("lapack_random_lo", 0, "lapack_random_symmetric_low_magnitude"),
    ("lapack_band", 0, "lapack_band_even_spectrum"),
    ("lapack_band_hi", 0, "lapack_band_even_high_magnitude"),
    ("lapack_band_lo", 0, "lapack_band_even_low_magnitude"),
)


def timed(function, repeats=7, warmup=2):
    for _ in range(warmup):
        result = function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        result = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, result


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=5907)
    args = parser.parse_args()

    target = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    for probes in (1, 2, 4, 8):
        median, samples, participation = timed(
            lambda p=probes: sub.geometric_participation(target, probes=p)
        )
        print(
            f"target probes={probes} median_ms={median:.6f} "
            f"samples={samples} range="
            f"[{participation.min().item():.4f}, "
            f"{participation.max().item():.4f}]",
            flush=True,
        )

    for index, (label, cond, case) in enumerate(CASES):
        matrix = generate_input(
            args.scan_batch,
            1024,
            cond,
            benchmark_input_seed(args.seed + index),
            case,
        )
        route, _ = sub._e094_fused_n1024_route(matrix)
        pieces = []
        for probes in (1, 2, 4, 8):
            value = sub.geometric_participation(matrix, probes=probes)
            pieces.append(
                f"p{probes}=[{value.min().item():.3f},"
                f"{value.max().item():.3f}]"
            )
        print(f"{label:20s} route={route:2d} " + " ".join(pieces), flush=True)


if __name__ == "__main__":
    main()
