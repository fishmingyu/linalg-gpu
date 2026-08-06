"""Paired timing and fuzz of the safe geometric block-factor candidate."""

from __future__ import annotations

from contextlib import contextmanager
import gc
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.e463_geometric352_combined import make_candidate
from research.e466_cqr352_factor_solve_attribution import make_cqr
from utils import clear_l2_cache


ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_LEAF = sub._e209_geometric_magnitude_split_n352
BLOCK_CQR = make_cqr("block_owned", "torch")
PROJECT_ONCE = make_candidate(26, True)


@contextmanager
def patched(cqr, leaf):
    sub.cholesky_orthonormalize = cqr
    sub._e209_geometric_magnitude_split_n352 = leaf
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        sub._e209_geometric_magnitude_split_n352 = ORIGINAL_LEAF


def parent(data, cqr, leaf):
    with patched(cqr, leaf):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 0, 780049, "lapack_dense_geometric_spectrum"
    )
    variants = [
        ("production", ORIGINAL_CQR, ORIGINAL_LEAF),
        ("cqr", BLOCK_CQR, ORIGINAL_LEAF),
        ("project_once", ORIGINAL_CQR, PROJECT_ONCE),
        ("cqr_project_once", BLOCK_CQR, PROJECT_ONCE),
    ]
    for _, cqr, leaf in variants:
        parent(data, cqr, leaf)
    torch.cuda.synchronize()
    samples = {name: [] for name, _, _ in variants}
    for pair in range(20):
        order = variants if pair % 2 == 0 else reversed(variants)
        for name, cqr, leaf in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            output = parent(data, cqr, leaf)
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
            del output
    for name, cqr, leaf in variants:
        output = parent(data, cqr, leaf)
        print(
            f"paired {name} median={statistics.median(samples[name]):.6f} "
            f"samples={samples[name]} check={check_implementation(data, output)}",
            flush=True,
        )
    del data
    gc.collect()

    seeds = (17, 5907, 99173, 20260703, 123456789, 271828, 424242)
    for candidate_name, cqr, leaf in (
        ("cqr", BLOCK_CQR, ORIGINAL_LEAF),
        ("cqr_project_once", BLOCK_CQR, PROJECT_ONCE),
    ):
        passed = 0
        for seed in seeds:
            data = generate_input(
                60, 1024, 0, seed, "lapack_dense_geometric_spectrum"
            )
            output = parent(data, cqr, leaf)
            check = check_implementation(data, output)
            print(f"fuzz {candidate_name} seed={seed} check={check}", flush=True)
            passed += int(check[0])
            del data, output
            gc.collect()
        print(f"fuzz {candidate_name} summary={passed}/{len(seeds)}", flush=True)


if __name__ == "__main__":
    main()
