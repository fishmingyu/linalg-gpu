"""E1367: schedule sweep for the numerically valid lower TF32x3 Gram170."""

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
OUTPUT = ROOT / "results/e1367_lower_gram170_schedule_sweep.json"
ORIGINAL = sub.cholesky_orthonormalize


@triton.jit
def _lower_gram_kernel(
    matrix, gram, rows_count: tl.constexpr, rank: tl.constexpr,
    block: tl.constexpr, kblock: tl.constexpr, pipeline_stages: tl.constexpr,
):
    batch = tl.program_id(0)
    ordinal = tl.program_id(1)
    tile_m = ((tl.sqrt(8.0 * ordinal + 1.0) - 1.0) * 0.5).to(tl.int32)
    tile_n = ordinal - tile_m * (tile_m + 1) // 2
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    acc = tl.zeros((block, block), dtype=tl.float32)
    for start in tl.range(0, rows_count, kblock, num_stages=pipeline_stages):
        inner = start + tl.arange(0, kblock)
        left = tl.load(
            matrix + batch * rows_count * rank + inner[:, None] * rank + rows[None, :],
            mask=(inner[:, None] < rows_count) & (rows[None, :] < rank), other=0.0,
        )
        right = tl.load(
            matrix + batch * rows_count * rank + inner[:, None] * rank + cols[None, :],
            mask=(inner[:, None] < rows_count) & (cols[None, :] < rank), other=0.0,
        )
        acc += tl.dot(tl.trans(left), right, input_precision="tf32x3")
    tl.store(
        gram + batch * rank * rank + rows[:, None] * rank + cols[None, :], acc,
        mask=(rows[:, None] < rank) & (cols[None, :] < rank),
    )


def lower_gram(matrix, config):
    block, kblock, warps, stages = config
    batch, rows, rank = matrix.shape
    output = torch.empty((batch, rank, rank), device=matrix.device, dtype=matrix.dtype)
    tiles = triton.cdiv(rank, block)
    _lower_gram_kernel[(batch, tiles * (tiles + 1) // 2)](
        matrix, output, rows_count=rows, rank=rank, block=block, kblock=kblock,
        pipeline_stages=stages, num_warps=warps, num_stages=stages,
    )
    return output


def candidate_cqr(matrix, config):
    gram = lower_gram(matrix, config)
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.0e-6 * scale[:, None])
    lower = torch.linalg.cholesky(gram)
    return sub.block_inverse_triangular_solve(matrix, lower, precision="high")


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, pairs):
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
    }


def capture(data):
    calls = []
    def wrapper(matrix, **kwargs):
        if matrix.shape[-1] == 170:
            calls.append((matrix.detach().clone(), dict(kwargs)))
        return ORIGINAL(matrix, **kwargs)
    sub.cholesky_orthonormalize = wrapper
    try:
        baseline = sub.custom_kernel(data)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL
    if len(calls) != 1:
        raise RuntimeError(len(calls))
    return baseline, calls[0]


@contextmanager
def patched(config):
    def wrapper(matrix, **kwargs):
        return candidate_cqr(matrix, config) if matrix.shape[-1] == 170 else ORIGINAL(matrix, **kwargs)
    sub.cholesky_orthonormalize = wrapper if config else ORIGINAL
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL


def parent(data, config):
    with patched(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(640, 512, 0, benchmark_input_seed(770004), "clustered")
    baseline, (matrix, kwargs) = capture(data)
    previous = torch.get_float32_matmul_precision()
    def reference_gram():
        old = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        output = matrix.mT @ matrix
        torch.set_float32_matmul_precision(old)
        return output
    torch.set_float32_matmul_precision(previous)

    configs = [
        (64, kblock, warps, stages)
        for kblock in (32, 64)
        for warps in (4, 8)
        for stages in (1, 2, 3, 4)
    ]
    lower_mask = torch.ones((170, 170), device=matrix.device, dtype=torch.bool).tril()
    reference = reference_gram()
    sweep = []
    for config in configs:
        try:
            gram = lower_gram(matrix, config)
            difference = float((reference[:, lower_mask] - gram[:, lower_mask]).abs().amax())
            timing = paired(reference_gram, lambda c=config: lower_gram(matrix, c), 12)
            error = None
        except Exception as exception:
            difference = None
            timing = None
            error = repr(exception)
        row = {"config": list(config), "lower_max_abs": difference, "gram_timing": timing, "error": error}
        sweep.append(row)
        print(json.dumps(row), flush=True)
    valid = [row for row in sweep if row["gram_timing"]]
    valid.sort(key=lambda row: row["gram_timing"]["candidate_median_ms"])
    finalists = valid[:2]
    for row in finalists:
        config = tuple(row["config"])
        base_stage = lambda: ORIGINAL(matrix, **kwargs)
        trial_stage = lambda c=config: candidate_cqr(matrix, c)
        q = trial_stage()
        row["stage_timing"] = paired(base_stage, trial_stage, 20)
        trial = parent(data, config)
        row["checker"] = list(check_implementation(data, trial))
        row["q_max_abs_vs_base"] = float((q - base_stage()).abs().amax())
        row["parent_timing"] = paired(
            lambda: parent(data, None), lambda c=config: parent(data, c), 28
        ) if row["checker"][0] else None
    best = max(
        finalists, key=lambda row: row["parent_timing"]["paired_saving_median_ms"]
        if row.get("parent_timing") else -1e9
    ) if finalists else None
    result = {
        "experiment": "E1367 lower Gram170 scheduling sweep",
        "submission_sha256": digest,
        "baseline_checker": list(check_implementation(data, baseline)),
        "matrix_shape": list(matrix.shape),
        "kwargs": kwargs,
        "sweep": sweep,
        "finalists": finalists,
        "best": best,
        "decision": (
            "CONTINUE_ROTATIONS" if best and best.get("checker", [False])[0]
            and best["parent_timing"]["paired_saving_median_ms"] >= 0.10
            and best["parent_timing"]["wins"] >= 21 else "NO_GO"
        ),
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
