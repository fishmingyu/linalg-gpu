"""Exact-hash stage ledger for the production mixed512 native-band block."""

from __future__ import annotations

import hashlib
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = (
    "1862646e82a51ee4fb477f88e80a951b653b6a1795d4c6f8c77e442eb1333acc"
)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash() -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(f"expected {EXPECTED_HASH}, got {actual}")


def timed(function, repeats=7):
    function()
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
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main() -> None:
    require_hash()
    seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, seed, "mixed")
    matrix = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    tridiagonal, reflectors = sub._e214_band32_to_tridiagonal_n512(matrix)
    count = matrix.shape[0]

    def solve_tridiagonal():
        vectors = torch.empty_like(matrix)
        values = torch.empty(
            (count, 512), device=matrix.device, dtype=matrix.dtype
        )
        workspace = torch.empty_like(matrix)
        sub._e187_mixed_tridiag24_kernel().launch(
            (count, 1, 1),
            (512, 1, 1),
            (tridiagonal, vectors, values, workspace),
        )
        return vectors, values

    tri_vectors, tri_values = solve_tridiagonal()
    repaired = sub._band16_repair_twisted512(
        tri_vectors, tri_values, gap=1.0e-4
    )
    phases = (
        (
            "band32_to_tridiagonal",
            lambda: sub._e214_band32_to_tridiagonal_n512(matrix),
        ),
        ("tridiagonal_solve", solve_tridiagonal),
        (
            "adjacent_repair",
            lambda: sub._band16_repair_twisted512(
                tri_vectors, tri_values, gap=1.0e-4
            ),
        ),
        (
            "sparse_wy_replay",
            lambda: sub._e243_band32_sparse_wy_replay(
                repaired, reflectors
            ),
        ),
        (
            "complete_band_block",
            lambda: sub._mixed512_owned_exact_packed(
                matrix[:0], matrix, 0
            )[1],
        ),
    )
    print(
        f"source_hash={source_hash()} seed={seed} batch={count}",
        flush=True,
    )
    for name, function in phases:
        median, samples = timed(function)
        print(
            f"stage={name} median={median:.6f} samples={samples}",
            flush=True,
        )
    output = sub._mixed512_owned_exact_packed(
        matrix[:0], matrix, 0
    )[1]
    print(f"check={check_implementation(matrix, output)}", flush=True)
    require_hash()


if __name__ == "__main__":
    main()
