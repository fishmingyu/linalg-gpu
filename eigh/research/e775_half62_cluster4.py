"""Re-evaluate safe cluster4 B32 chase at block-secular's batch62 geometry."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e756_block_secular1024_math import route_masks
from research import e727_mixed512_cluster4_quad as cluster4
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
OUTPUT = ROOT / "results/e775_half62_cluster4.json"
PRODUCTION = sub._e214_band32_to_tridiagonal_n512


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e214_band32_to_tridiagonal_n512 = (
        cluster4.candidate if candidate else PRODUCTION
    )
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = PRODUCTION


def timed(function, pairs=12):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(pairs):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def solve(halves, candidate):
    with patched(candidate):
        return sub._mixed512_owned_exact_packed(
            halves[:0], halves, 0
        )[1]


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

    production_tri, _ = PRODUCTION(halves)
    candidate_tri, _ = cluster4.candidate(halves)
    production_output = solve(halves, False)
    candidate_output = solve(halves, True)
    equivalence = {
        "tridiagonal_bitwise": bool(
            torch.equal(production_tri, candidate_tri)
        ),
        "tridiagonal_max_abs": float(
            (production_tri - candidate_tri).abs().amax()
        ),
        "vectors_bitwise": bool(
            torch.equal(production_output[0], candidate_output[0])
        ),
        "values_bitwise": bool(
            torch.equal(production_output[1], candidate_output[1])
        ),
        "finite": bool(
            torch.isfinite(candidate_output[0]).all()
            and torch.isfinite(candidate_output[1]).all()
        ),
    }
    chase = {
        "production": timed(lambda: PRODUCTION(halves)),
        "candidate": timed(lambda: cluster4.candidate(halves)),
    }
    parent = {
        "production": timed(lambda: solve(halves, False)),
        "candidate": timed(lambda: solve(halves, True)),
    }
    result = {
        "experiment": "E775 half62 cluster4 safe-final",
        "submission_sha256": EXPECTED_HASH,
        "shape": list(halves.shape),
        "equivalence": equivalence,
        "chase12": chase,
        "chase_saving_ms": (
            chase["production"]["median_ms"]
            - chase["candidate"]["median_ms"]
        ),
        "half_solver12": parent,
        "half_solver_saving_ms": (
            parent["production"]["median_ms"]
            - parent["candidate"]["median_ms"]
        ),
        "submission_modified": False,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
