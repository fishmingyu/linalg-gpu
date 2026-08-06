"""Attribute the seed-99173 geometric failure between CQR and leaf budgets."""

from __future__ import annotations

from contextlib import contextmanager

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.e463_geometric352_combined import make_candidate
from research.e466_cqr352_factor_solve_attribution import make_cqr


ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_LEAF = sub._e209_geometric_magnitude_split_n352


@contextmanager
def patched(cqr, leaf):
    sub.cholesky_orthonormalize = cqr
    sub._e209_geometric_magnitude_split_n352 = leaf
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        sub._e209_geometric_magnitude_split_n352 = ORIGINAL_LEAF


@torch.no_grad()
def main():
    data = generate_input(
        60, 1024, 0, 99173, "lapack_dense_geometric_spectrum"
    )
    cqr = make_cqr("block_owned", "torch")
    variants = [("production", ORIGINAL_CQR, ORIGINAL_LEAF)]
    for iterations in (23, 24, 25, 26):
        for project_once in (True, False):
            leaf = make_candidate(iterations, project_once)
            variants.append((f"leaf{iterations}_{int(project_once)}", ORIGINAL_CQR, leaf))
            variants.append((f"combo{iterations}_{int(project_once)}", cqr, leaf))
    variants.append(("cqr_only", cqr, ORIGINAL_LEAF))
    for name, cqr_fn, leaf_fn in variants:
        with patched(cqr_fn, leaf_fn):
            output = sub.custom_kernel(data)
            direct = sub._lowrank_geometric352_eigh(data)
        print(
            f"{name} parent={check_implementation(data, output)} "
            f"direct={check_implementation(data, direct)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
