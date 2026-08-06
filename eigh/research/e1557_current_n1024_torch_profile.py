"""E1557: current-source torch profiler for the three scored n1024 routes."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
SPECS = {
    "dense": (2, 75342, "dense"),
    "nearrank": (0, 770005, "nearrank"),
    "geometric": (0, 780007, "lapack_dense_geometric_spectrum"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("case", choices=SPECS)
    args = parser.parse_args()
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    cond, declared, case = SPECS[args.case]
    data = generate_input(60, 1024, cond, benchmark_input_seed(declared), case)
    for _ in range(3):
        sub.custom_kernel(data)
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
    ) as profile:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    print(profile.key_averages().table(
        sort_by="self_cuda_time_total", row_limit=80,
    ))


if __name__ == "__main__":
    main()
