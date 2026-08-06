"""Minimal NCU target for the n1024 sparse compact-WY replay."""

from __future__ import annotations

import torch

import submission as sub
from research.e300_exact1024_band32 import tridiag_solve
from research.e301_sparse_wy1024 import sparse_replay
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e437_exact1024_cluster4 import exact35


@torch.no_grad()
def main():
    matrix = exact35()
    band, _ = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=False
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
    vectors, _ = tridiag_solve(tridiagonal)
    sparse_replay(vectors, reflectors)
    torch.cuda.synchronize()
    sparse_replay(vectors, reflectors)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
