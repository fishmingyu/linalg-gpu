"""E1366: triangular-launch TF32x3 Gram for rank-170 Cholesky QR."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1366_clustered_lower_gram170_tf32x3.json"
ORIGINAL = sub.cholesky_orthonormalize


@triton.jit
def _lower_gram170_tf32x3_kernel(
    matrix, gram, rows_count: tl.constexpr, rank: tl.constexpr,
    block: tl.constexpr,
):
    batch = tl.program_id(0)
    ordinal = tl.program_id(1)
    tile_m = ((tl.sqrt(8.0 * ordinal + 1.0) - 1.0) * 0.5).to(tl.int32)
    tile_n = ordinal - tile_m * (tile_m + 1) // 2
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    acc = tl.zeros((block, block), dtype=tl.float32)
    for start in tl.range(0, rows_count, block, num_stages=3):
        inner = start + tl.arange(0, block)
        left = tl.load(
            matrix + batch * rows_count * rank
            + inner[:, None] * rank + rows[None, :],
            mask=(inner[:, None] < rows_count) & (rows[None, :] < rank),
            other=0.0,
        )
        right = tl.load(
            matrix + batch * rows_count * rank
            + inner[:, None] * rank + cols[None, :],
            mask=(inner[:, None] < rows_count) & (cols[None, :] < rank),
            other=0.0,
        )
        acc += tl.dot(tl.trans(left), right, input_precision="tf32x3")
    tl.store(
        gram + batch * rank * rank + rows[:, None] * rank + cols[None, :],
        acc,
        mask=(rows[:, None] < rank) & (cols[None, :] < rank),
    )


def lower_gram(matrix, block):
    batch, rows, rank = matrix.shape
    output = torch.empty((batch, rank, rank), device=matrix.device, dtype=matrix.dtype)
    tiles = triton.cdiv(rank, block)
    triangular_tiles = tiles * (tiles + 1) // 2
    _lower_gram170_tf32x3_kernel[(batch, triangular_tiles)](
        matrix, output, rows_count=rows, rank=rank, block=block,
        num_warps=4 if block == 32 else 8, num_stages=3,
    )
    return output


def candidate_cqr(matrix, block):
    gram = lower_gram(matrix, block)
    diagonal_scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.0e-6 * diagonal_scale[:, None])
    lower = torch.linalg.cholesky(gram)
    return sub.block_inverse_triangular_solve(matrix, lower, precision="high")


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, pairs=24):
    base(); candidate(); torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(function) for name, function in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


def capture(data):
    calls = []
    def wrapper(matrix, **kwargs):
        if matrix.shape[-1] == 170:
            calls.append((matrix.detach().clone(), dict(kwargs)))
        return ORIGINAL(matrix, **kwargs)
    sub.cholesky_orthonormalize = wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL
    if len(calls) != 1:
        raise RuntimeError(f"rank170 calls: {len(calls)}")
    return output, calls[0]


@contextmanager
def patched(block):
    def wrapper(matrix, **kwargs):
        return candidate_cqr(matrix, block) if matrix.shape[-1] == 170 else ORIGINAL(matrix, **kwargs)
    sub.cholesky_orthonormalize = wrapper if block else ORIGINAL
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL


def parent(data, block):
    with patched(block):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(640, 512, 0, benchmark_input_seed(770004), "clustered")
    baseline, (matrix, kwargs) = capture(data)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    reference = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    base_stage = lambda: ORIGINAL(matrix, **kwargs)
    rows = []
    for block in (32, 64):
        gram = lower_gram(matrix, block)
        lower_mask = torch.ones((170, 170), device=matrix.device, dtype=torch.bool).tril()
        difference = (reference[:, lower_mask] - gram[:, lower_mask]).abs()
        trial_stage = lambda b=block: candidate_cqr(matrix, b)
        q = trial_stage()
        stage = paired(base_stage, trial_stage, 24)
        trial = parent(data, block)
        checker = list(check_implementation(data, trial))
        parent_timing = paired(
            lambda: parent(data, None), lambda b=block: parent(data, b), 32
        ) if checker[0] else None
        row = {
            "block": block,
            "gram_lower_max_abs": float(difference.amax()),
            "q_max_abs_vs_base": float((q - base_stage()).abs().amax()),
            "stage": stage,
            "checker": checker,
            "parent": parent_timing,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    valid = [row for row in rows if row["checker"][0] and row["parent"]]
    best = max(valid, key=lambda row: row["parent"]["paired_saving_median_ms"]) if valid else None
    result = {
        "experiment": "E1366 lower-only clustered rank170 TF32x3 Gram",
        "submission_sha256": digest,
        "baseline_checker": list(check_implementation(data, baseline)),
        "matrix_shape": list(matrix.shape),
        "kwargs": kwargs,
        "rows": rows,
        "best": best,
        "decision": (
            "CONTINUE_ROTATIONS"
            if best and best["parent"]["paired_saving_median_ms"] >= 0.10
            and best["parent"]["wins"] >= 24
            else "NO_GO"
        ),
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
