"""E1139: throughput/accuracy gate for an FP8 large-matrix sign step.

The production low-precision sign recurrence stores FP16 state and executes
two FP16 batched GEMMs per cubic Newton step.  This prototype casts tiles in
registers to E4M3, accumulates in FP32, and keeps the inter-step workspace and
result in FP16.  It is deliberately only a one-step gate: no parent is patched
unless the complete cast-inclusive step is at least 1.5x faster.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e1224ddf811ca84d2dc81abebb5845dba863b808ba3a32658ffc992b4b1cfb8"
OUTPUT = ROOT / "results/e1139_fp8_sign_step.json"


@triton.jit
def fp8_square_kernel(
    matrix, output, n: tl.constexpr, block: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    accumulator = tl.zeros((block, block), tl.float32)
    for start in tl.range(0, n, block, num_stages=3):
        inner = start + tl.arange(0, block)
        left = tl.load(
            matrix + batch * n * n + rows[:, None] * n + inner[None, :]
        ).to(tl.float8e4nv)
        right = tl.load(
            matrix + batch * n * n + inner[:, None] * n + cols[None, :]
        ).to(tl.float8e4nv)
        accumulator += tl.dot(left, right, out_dtype=tl.float32)
    tl.store(
        output + batch * n * n + rows[:, None] * n + cols[None, :],
        accumulator,
    )


@triton.jit
def fp8_cubic_kernel(
    matrix, square, output, n: tl.constexpr, block: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    accumulator = tl.zeros((block, block), tl.float32)
    for start in tl.range(0, n, block, num_stages=3):
        inner = start + tl.arange(0, block)
        left = tl.load(
            matrix + batch * n * n + rows[:, None] * n + inner[None, :]
        ).to(tl.float8e4nv)
        right = tl.load(
            square + batch * n * n + inner[:, None] * n + cols[None, :]
        ).to(tl.float8e4nv)
        accumulator += tl.dot(left, right, out_dtype=tl.float32)
    old = tl.load(
        matrix + batch * n * n + rows[:, None] * n + cols[None, :]
    ).to(tl.float32)
    tl.store(
        output + batch * n * n + rows[:, None] * n + cols[None, :],
        1.5 * old - 0.5 * accumulator,
    )


@torch.no_grad()
def candidate(matrix, block=64):
    batch, n, _ = matrix.shape
    square = torch.empty_like(matrix)
    output = torch.empty_like(matrix)
    grid = (batch, triton.cdiv(n, block), triton.cdiv(n, block))
    fp8_square_kernel[grid](
        matrix, square, n=n, block=block, num_warps=4, num_stages=1
    )
    fp8_cubic_kernel[grid](
        matrix, square, output, n=n, block=block, num_warps=4, num_stages=1
    )
    return output


@torch.no_grad()
def production(matrix):
    square = torch.bmm(matrix, matrix)
    return torch.baddbmm(matrix, matrix, square, beta=1.5, alpha=-0.5)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(old, new, pairs=20):
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline, trial, ratios = [], [], []
    for index in range(pairs):
        arms = (("old", old), ("new", new))
        if index & 1:
            arms = tuple(reversed(arms))
        row = {name: elapsed(fn) for name, fn in arms}
        baseline.append(row["old"])
        trial.append(row["new"])
        ratios.append(row["old"] / row["new"])
    return {
        "production_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(trial),
        "paired_speedup_median": statistics.median(ratios),
        "wins": sum(value > 1.0 for value in ratios),
        "pairs": pairs,
        "production_samples_ms": baseline,
        "candidate_samples_ms": trial,
    }


@torch.no_grad()
def initial_sign(batch, n, seed):
    matrix = generate_input(
        batch, n, 2, benchmark_input_seed(seed), "dense"
    )
    center = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    # Frobenius is a conservative scale for this one-step arithmetic gate and
    # keeps every E4M3 operand in range.  Parent experiments will use the exact
    # production Lanczos radius if this throughput gate passes.
    radius = matrix.square().sum(dim=(-2, -1)).sqrt().clamp_min(1.0e-20)
    return sub._shift_scale_symmetric_half(matrix, center, radius)


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    result = {
        "experiment": "E1139 cast-inclusive FP8 E4M3 cubic sign step",
        "submission_sha256": digest,
        "cases": {},
        "submission_modified": False,
    }
    for label, batch, n, seed in (
        ("dense1024_root", 60, 1024, 75342),
        ("dense512_wave", 120, 512, 1029),
    ):
        matrix = initial_sign(batch, n, seed)
        reference = production(matrix)
        trial = candidate(matrix)
        scale = reference.float().abs().amax().clamp_min(1.0e-30)
        difference = (trial.float() - reference.float())
        timing = paired(
            lambda matrix=matrix: production(matrix),
            lambda matrix=matrix: candidate(matrix),
        )
        result["cases"][label] = {
            "shape": list(matrix.shape),
            "finite": bool(torch.isfinite(trial).all()),
            "max_abs": float(difference.abs().amax()),
            "relative_max": float(difference.abs().amax() / scale),
            "rms": float(difference.square().mean().sqrt()),
            "timing": timing,
        }
        print(label, result["cases"][label], flush=True)
        del matrix, reference, trial, difference
    speedups = [
        row["timing"]["paired_speedup_median"]
        for row in result["cases"].values()
    ]
    result["decision"] = (
        "CONTINUE_NUMERICAL_SCHEDULE"
        if min(speedups) >= 1.5
        else "NO_GO_THROUGHPUT"
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
