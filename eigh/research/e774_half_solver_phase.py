"""Default-stream phase ledger for the 62 n512 halves in block-secular."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e756_block_secular1024_math import route_masks


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
OUTPUT = ROOT / "results/e774_half_solver_phase.json"


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def solve(halves: torch.Tensor):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    events[0].record()
    tridiagonal, reflectors = sub._e214_band32_to_tridiagonal_n512(halves)
    events[1].record()
    count = halves.shape[0]
    vectors = torch.empty_like(halves)
    values = torch.empty((count, 512), device=halves.device)
    workspace = torch.empty_like(halves)
    sub._e187_mixed_tridiag24_kernel().launch(
        (count * sub._E187_MIXED_TRI24_SHARDS, 1, 1),
        (sub._E187_MIXED_TRI24_EIGEN_PER_SHARD, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    events[2].record()
    vectors = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )
    events[3].record()
    vectors = sub._e243_band32_sparse_wy_replay(vectors, reflectors)
    events[4].record()
    values.add_(0.0)
    events[5].record()
    events[-1].synchronize()
    names = ("chase", "tridiag_solve", "repair", "replay", "tail")
    return {
        name: float(events[i].elapsed_time(events[i + 1]))
        for i, name in enumerate(names)
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, _, _, exact_mask = route_masks(data)
    exact = data[exact_mask].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
    )
    band = torch.cat((reduced, exact[native].contiguous()), dim=0)
    halves = torch.cat(
        (band[:, :512, :512], band[:, 512:, 512:]), dim=0
    ).contiguous()
    solve(halves)
    samples = [solve(halves) for _ in range(8)]
    medians = {
        key: float(torch.tensor([row[key] for row in samples]).median())
        for key in samples[0]
    }
    result = {
        "experiment": "E774 block-secular half62 phase ledger",
        "submission_sha256": EXPECTED_HASH,
        "shape": list(halves.shape),
        "samples_ms": samples,
        "median_ms": medians,
        "sum_median_ms": sum(medians.values()),
        "submission_modified": False,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
