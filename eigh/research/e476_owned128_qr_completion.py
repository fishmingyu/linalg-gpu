"""Test QR completion of the fast but occasionally collapsed owned n128 EVD."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import generate_input
from research.e473_block_jacobi1024_math import round_robin
import research.e474_block_jacobi1024_tiled as tiled
from utils import clear_l2_cache


def owned_qr(packed, solver):
    flat = packed.flatten(0, 1).contiguous()
    rotations, _ = sub._e196_lapack_n128_leaf_eigh(flat)
    rotations, _ = torch.linalg.qr(rotations)
    overlap = rotations[:, :64, :].square().sum(dim=1)
    assignment = overlap.argsort(dim=1, descending=True)
    rotations = rotations.gather(
        2, assignment[:, None, :].expand(-1, 128, -1)
    )
    return rotations.reshape(packed.shape[0], 8, 128, 128)


def owned_polar_qr(packed, solver):
    # One polar step first reduces the perturbation presented to Householder
    # QR for the well-conditioned majority.  The QR still completes deficient
    # clusters deterministically.
    flat = packed.flatten(0, 1).contiguous()
    rotations, _ = sub._e196_lapack_n128_leaf_eigh(flat)
    gram = rotations.mT @ rotations
    rotations = torch.baddbmm(
        rotations, rotations, gram, beta=1.5, alpha=-0.5
    )
    rotations, _ = torch.linalg.qr(rotations)
    overlap = rotations[:, :64, :].square().sum(dim=1)
    assignment = overlap.argsort(dim=1, descending=True)
    rotations = rotations.gather(
        2, assignment[:, None, :].expand(-1, 128, -1)
    )
    return rotations.reshape(packed.shape[0], 8, 128, 128)


@torch.no_grad()
def main():
    data = generate_input(4, 1024, 2, 770044, "mixed")
    pairs = round_robin(16)[0]
    left = torch.tensor([x[0] for x in pairs], device=data.device, dtype=torch.int32)
    right = torch.tensor([x[1] for x in pairs], device=data.device, dtype=torch.int32)
    packed = torch.empty((4, 8, 128, 128), device=data.device)
    tiled.pack_principal128[(32,)](
        data, left, right, packed,
        pairs=8, n=1024, local=128, num_warps=8, num_stages=1,
    )
    for name, function in (("owned_qr", owned_qr), ("owned_polar_qr", owned_polar_qr)):
        function(packed, name)
        torch.cuda.synchronize()
        samples = []
        for _ in range(11):
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            function(packed, name)
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end))
        print(
            f"local {name} median={statistics.median(samples):.6f} samples={samples}",
            flush=True,
        )
        original = tiled.local_eigh
        tiled.local_eigh = function
        try:
            tiled.run(data, name, 2, sweeps=9)
        finally:
            tiled.local_eigh = original


if __name__ == "__main__":
    main()
