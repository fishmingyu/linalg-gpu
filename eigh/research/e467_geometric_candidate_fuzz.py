"""Seed/batch fuzz for the E466 geometric CQR + leaf candidate."""

from __future__ import annotations

from contextlib import contextmanager
import gc

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.e463_geometric352_combined import make_candidate
from research.e466_cqr352_factor_solve_attribution import make_cqr


ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_LEAF = sub._e209_geometric_magnitude_split_n352
CANDIDATE_CQR = make_cqr("block_owned", "torch")
CANDIDATE_LEAF = make_candidate(23, True)


@contextmanager
def patched(cqr=CANDIDATE_CQR, leaf=CANDIDATE_LEAF):
    sub.cholesky_orthonormalize = cqr
    sub._e209_geometric_magnitude_split_n352 = leaf
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        sub._e209_geometric_magnitude_split_n352 = ORIGINAL_LEAF


def timed_parent(data):
    with patched():
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        output = sub.custom_kernel(data)
        end.record()
        end.synchronize()
    return output, begin.elapsed_time(end)


@torch.no_grad()
def main():
    configurations = [
        (60, 780049),
        (60, 17),
        (60, 5907),
        (60, 99173),
        (60, 20260703),
        (60, 123456789),
        (16, 780091),
        (4, 920051),
        (1, 314159),
    ]
    passed = 0
    for batch, seed in configurations:
        data = generate_input(
            batch, 1024, 0, seed, "lapack_dense_geometric_spectrum"
        )
        output, elapsed = timed_parent(data)
        check = check_implementation(data, output)
        # The direct approximate output exposes whether certification happened
        # to hide an unsafe matrix through its exact repair path.
        with patched():
            direct = sub._lowrank_geometric352_eigh(data)
        direct_check = check_implementation(data, direct)
        print(
            f"batch={batch} seed={seed} elapsed={elapsed:.6f} "
            f"parent={check} direct={direct_check}",
            flush=True,
        )
        passed += int(check[0] and direct_check[0])
        del data, output, direct
        gc.collect()
    print(f"summary={passed}/{len(configurations)}", flush=True)


if __name__ == "__main__":
    main()
