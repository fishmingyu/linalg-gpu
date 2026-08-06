"""Launch-level phase profile of geometric1024 compact-WY completion."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@torch.no_grad()
def make_seed() -> torch.Tensor:
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    eye = torch.eye(1024, device=data.device).expand(60, -1, -1)
    basis = eye[:, :, :352].clone()
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        basis = data @ (data @ basis)
        torch.set_float32_matmul_precision("highest")
        basis = sub.cholesky_orthonormalize(
            basis, passes=1, ridge=3.0e-6, final_ridge=1.0e-7,
            inverse_precision="high",
        )
        torch.set_float32_matmul_precision("high")
        basis = data @ (data @ basis)
        seed = torch.empty((60, 1024, 384), device=data.device)
        seed[:, :, :352] = basis
        seed[:, :, 352:] = eye[:, :, 352:384]
        return seed
    finally:
        torch.set_float32_matmul_precision(old)


def event() -> torch.cuda.Event:
    return torch.cuda.Event(enable_timing=True)


@torch.no_grad()
def instrumented(seed: torch.Tensor):
    marks = [event() for _ in range(8)]
    old = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        marks[0].record()
        h = torch.empty((60, 1024, 1024), device=seed.device)
        h[:, :, :384] = seed
        tau = torch.empty((60, 1024), device=seed.device)
        marks[1].record()
        first = sub._factor_pair(None, h, tau, 0, 0, 384)
        marks[2].record()
        second = sub._factor_pair(None, h, tau, 2, 192, 384)
        marks[3].record()
        result = sub._e392_batched_identity1024(60, seed.device)
        marks[4].record()

        # paired_replay=True: the two exact T192 nodes.
        first_replay = True
        replay_marks = []
        for offset, reflector, triangular in reversed(
            [(0, first[0], first[1]), (192, second[0], second[1])]
        ):
            active = result[:, offset:, offset:] if offset else result
            projection = reflector.mT if first_replay else reflector.mT @ active
            active -= reflector @ (triangular.mT @ projection)
            replay_marks.append(event())
            replay_marks[-1].record()
            first_replay = False
        marks[5].record()
        gram = result.mT @ result
        marks[6].record()
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        result = result @ gram
        marks[7].record()
        marks[7].synchronize()
        values = {
            "seed_copy": marks[0].elapsed_time(marks[1]),
            "factor_pair_0_192": marks[1].elapsed_time(marks[2]),
            "factor_pair_192_384": marks[2].elapsed_time(marks[3]),
            "identity": marks[3].elapsed_time(marks[4]),
            "replay_pair_192_384": marks[4].elapsed_time(replay_marks[0]),
            "replay_pair_0_192": replay_marks[0].elapsed_time(replay_marks[1]),
            "newton_gram": marks[5].elapsed_time(marks[6]),
            "newton_apply": marks[6].elapsed_time(marks[7]),
            "total": marks[0].elapsed_time(marks[7]),
        }
        return result, values
    finally:
        torch.set_float32_matmul_precision(old)


@torch.no_grad()
def main() -> None:
    seed = make_seed()
    for _ in range(3):
        output, _ = instrumented(seed)
        del output
    samples = []
    for _ in range(11):
        clear_l2_cache()
        output, row = instrumented(seed)
        samples.append(row)
        del output
    medians = {
        key: statistics.median(row[key] for row in samples)
        for key in samples[0]
    }
    result = {
        "device": torch.cuda.get_device_name(),
        "seed": benchmark_input_seed(780007),
        "shape": list(seed.shape),
        "medians_ms": medians,
        "samples_ms": samples,
    }
    path = Path("results/bw440_geometric_completion_profile.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
