"""E1365: shape-specific TF32x3 Gram for clustered rank-170 CQR."""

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
OUTPUT = ROOT / "results/e1365_clustered_gram170_tf32x3.json"
ORIGINAL_CQR = sub.cholesky_orthonormalize


@triton.jit
def _gram170_tf32x3_kernel(
    matrix, gram, rows_count: tl.constexpr, rank: tl.constexpr,
    block: tl.constexpr,
):
    batch = tl.program_id(0)
    tile_m = tl.program_id(1)
    tile_n = tl.program_id(2)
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


def gram_tf32x3(matrix, block):
    batch, rows, rank = matrix.shape
    output = torch.empty((batch, rank, rank), device=matrix.device, dtype=matrix.dtype)
    tiles = triton.cdiv(rank, block)
    _gram170_tf32x3_kernel[(batch, tiles, tiles)](
        matrix, output, rows_count=rows, rank=rank, block=block,
        num_warps=4 if block == 32 else 8, num_stages=3,
    )
    return output


def candidate_cqr(matrix, block):
    gram = gram_tf32x3(matrix, block)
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
        return ORIGINAL_CQR(matrix, **kwargs)
    sub.cholesky_orthonormalize = wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
    if len(calls) != 1:
        raise RuntimeError(f"rank170 calls: {len(calls)}")
    return output, calls[0]


@contextmanager
def patched(block):
    def wrapper(matrix, **kwargs):
        if matrix.shape[-1] == 170:
            return candidate_cqr(matrix, block)
        return ORIGINAL_CQR(matrix, **kwargs)
    sub.cholesky_orthonormalize = wrapper if block else ORIGINAL_CQR
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR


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
    old_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    reference_gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(old_precision)
    base_stage = lambda: ORIGINAL_CQR(matrix, **kwargs)
    rows = []
    for block in (32, 64):
        candidate_gram = gram_tf32x3(matrix, block)
        gram_difference = (reference_gram - candidate_gram).abs()
        trial_stage = lambda b=block: candidate_cqr(matrix, b)
        try:
            q = trial_stage()
            stage = paired(base_stage, trial_stage, 24)
            trial = parent(data, block)
            checker = list(check_implementation(data, trial))
            parent_timing = paired(
                lambda: parent(data, None), lambda b=block: parent(data, b), 28
            ) if checker[0] else None
            error = None
        except Exception as exception:
            q = None
            stage = None
            checker = [False, f"{type(exception).__name__}: {exception}"]
            parent_timing = None
            error = repr(exception)
        row = {
            "block": block,
            "gram_max_abs": float(gram_difference.amax()),
            "gram_max_relative_to_scale": float(
                gram_difference.amax() / reference_gram.abs().amax().clamp_min(1e-30)
            ),
            "stage": stage,
            "checker": checker,
            "parent": parent_timing,
            "error": error,
        }
        if q is not None:
            row["q_max_abs_vs_base"] = float((q - base_stage()).abs().amax())
        rows.append(row)
        print(json.dumps(row), flush=True)
    valid = [row for row in rows if row["checker"][0] and row["parent"]]
    best = max(valid, key=lambda row: row["parent"]["paired_saving_median_ms"]) if valid else None
    result = {
        "experiment": "E1365 clustered rank170 TF32x3 Gram",
        "submission_sha256": digest,
        "baseline_checker": list(check_implementation(data, baseline)),
        "matrix_shape": list(matrix.shape),
        "kwargs": kwargs,
        "rows": rows,
        "best": best,
        "decision": (
            "CONTINUE_ROTATIONS"
            if best and best["parent"]["paired_saving_median_ms"] >= 0.10
            and best["parent"]["wins"] >= 20
            else "NO_GO"
        ),
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
