"""E1164: two selected-column CTAs plus one final CTA per nearrank matrix."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c92e23c225aea1d0da5d698cbe6247a92d3e42c281dc205a68d00e66fa7b62dd"
OUTPUT = ROOT / "results/e1164_nearrank_certificate_two_tile.json"
ORIGINAL = sub._e1163_certify_nearrank1024_output


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def _selected_partial(
    selected_vectors,
    selected_values,
    products,
    gram,
    workspace,
    n: tl.constexpr,
    selected_count: tl.constexpr,
    block_cols: tl.constexpr,
):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    columns = tile * block_cols + tl.arange(0, block_cols)
    rows = tl.arange(0, n)
    product = tl.load(
        products
        + batch * n * selected_count
        + rows[:, None] * selected_count
        + columns[None, :]
    )
    vector = tl.load(
        selected_vectors
        + batch * n * selected_count
        + rows[:, None] * selected_count
        + columns[None, :]
    )
    local_values = tl.load(
        selected_values + batch * selected_count + columns
    )
    residual = tl.sum(
        tl.abs(product - vector * local_values[None, :]), axis=0
    )
    gram_rows = tl.arange(0, selected_count)
    gram_values = tl.load(
        gram
        + batch * selected_count * selected_count
        + gram_rows[:, None] * selected_count
        + columns[None, :]
    )
    gram_values -= gram_rows[:, None] == columns[None, :]
    orthogonality = tl.sum(tl.abs(gram_values), axis=0)
    base = batch * 4
    tl.store(workspace + base + tile, tl.max(residual, axis=0))
    tl.store(
        workspace + base + 2 + tile,
        tl.max(orthogonality, axis=0),
    )


@triton.jit
def _final(
    workspace,
    values,
    matrix_scale,
    safe,
    matrix_scale_stride: tl.constexpr,
    eigen_limit: tl.constexpr,
    ordering_limit: tl.constexpr,
    n: tl.constexpr,
):
    batch = tl.program_id(0)
    columns = tl.arange(0, n)
    value = tl.load(values + batch * n + columns)
    right = tl.load(
        values + batch * n + columns + 1,
        mask=(columns + 1) < n,
        other=float("inf"),
    )
    ordering_error = tl.max(value - right, axis=0)
    value_scale = tl.maximum(tl.max(tl.abs(value), axis=0), 1.0)
    base = batch * 4
    eigen_residual = tl.maximum(
        tl.load(workspace + base), tl.load(workspace + base + 1)
    )
    orthogonality_score = tl.maximum(
        tl.load(workspace + base + 2),
        tl.load(workspace + base + 3),
    )
    scale = tl.maximum(
        tl.load(matrix_scale + batch * matrix_scale_stride), 1.0e-30
    )
    eigen_score = eigen_residual / scale
    ordering_score = ordering_error / value_scale
    decision = (
        (eigen_score <= eigen_limit)
        & (orthogonality_score <= 0.002)
        & (ordering_score <= ordering_limit)
        & (eigen_score == eigen_score)
        & (orthogonality_score == orthogonality_score)
        & (ordering_score == ordering_score)
        & (tl.abs(eigen_score) < float("inf"))
        & (tl.abs(orthogonality_score) < float("inf"))
        & (tl.abs(ordering_score) < float("inf"))
    )
    tl.store(safe + batch, decision)


@torch.no_grad()
def candidate(data, vectors, values, windows, matrix_scale):
    batch = data.shape[0]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        gaps = (values[:, 1:] - values[:, :-1]).abs()
        relative_gap = torch.minimum(
            gaps[:, :-1], gaps[:, 1:]
        ) / values[:, 1:-1].abs().clamp_min(1.0e-30)
        indices = (
            relative_gap[:, 255:].topk(8, dim=1, largest=False).indices
            + 256
        )
        fixed = torch.arange(252, 260, device=data.device)[None].expand(
            batch, -1
        )
        indices = torch.cat((indices, fixed), dim=1)
        selected_vectors = vectors.gather(
            2, indices[:, None, :].expand(-1, 1024, -1)
        )
        selected_values = values.gather(1, indices)
        products = data @ selected_vectors
        gram = selected_vectors.mT @ selected_vectors
        workspace = torch.empty((batch, 4), device=data.device)
        safe = torch.empty((batch,), device=data.device, dtype=torch.bool)
        _selected_partial[(batch, 2)](
            selected_vectors,
            selected_values,
            products,
            gram,
            workspace,
            n=1024,
            selected_count=16,
            block_cols=8,
            num_warps=8,
            num_stages=1,
        )
        eps = torch.finfo(torch.float32).eps
        _final[(batch,)](
            workspace,
            values,
            matrix_scale,
            safe,
            matrix_scale_stride=matrix_scale.stride(0),
            eigen_limit=0.82 * 200.0 * 1024.0 * eps,
            ordering_limit=0.975 * 100.0 * 1024.0 * eps,
            n=1024,
            num_warps=8,
            num_stages=1,
        )
    finally:
        torch.set_float32_matmul_precision(previous)
    if bool(safe.all().item()):
        return vectors, values
    repair = ~safe
    exact_values, exact_vectors = torch.linalg.eigh(data[repair].contiguous())
    vectors = vectors.clone()
    values = values.clone()
    vectors[repair] = exact_vectors
    values[repair] = exact_values
    return vectors, values


@contextmanager
def enabled(value):
    sub._e1163_certify_nearrank1024_output = candidate if value else ORIGINAL
    try:
        yield
    finally:
        sub._e1163_certify_nearrank1024_output = ORIGINAL


@torch.no_grad()
def parent(data, value):
    with enabled(value):
        return sub.custom_kernel(data)


def elapsed(data, value):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = parent(data, value)
    end.record()
    end.synchronize()
    result = float(begin.elapsed_time(end))
    del output
    return result


def paired(data, pairs=32):
    for value in (False, True, True, False):
        output = parent(data, value)
        del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {value: elapsed(data, value) for value in order}
        base.append(row[False])
        trial.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    baseline = parent(data, False)
    trial = parent(data, True)
    equality = {
        "vectors": bool(torch.equal(baseline[0], trial[0])),
        "values": bool(torch.equal(baseline[1], trial[1])),
    }
    checker = list(check_implementation(data, trial))
    del baseline, trial
    result = {
        "experiment": "E1164 nearrank two-tile certificate",
        "submission_sha256": EXPECTED,
        "output_bitwise": equality,
        "checker": checker,
        "parent_timing": paired(data),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
