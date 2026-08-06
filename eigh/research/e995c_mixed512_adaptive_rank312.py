"""E995c: adaptive rank312 screen for the pooled dense/PSD specialist."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e980_dense512_n312_tf32_replay as rank312
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e995c_mixed512_adaptive_rank312_e33fa851.json"
ORIGINAL = sub.mixed_dense_fast
RANK = 312
_LAST_RISK = None


@triton.jit
def _merge_values(top_values, values, negative_counts, R: tl.constexpr):
    batch = tl.program_id(0)
    columns = tl.arange(0, 512)
    top = tl.load(
        top_values + batch * R + columns,
        mask=columns < R,
        other=0.0,
    )
    negative = tl.sum(
        tl.where(columns < R, top < 0.0, 0).to(tl.int32), axis=0
    )
    tl.store(negative_counts + batch, negative)
    tail = 512 - R
    from_negative = columns < negative
    from_tail = (columns >= negative) & (columns < negative + tail)
    source_column = tl.where(from_negative, columns, columns - tail)
    source_value = tl.load(
        top_values + batch * R + source_column,
        mask=~from_tail & (source_column >= 0) & (source_column < R),
        other=0.0,
    )
    tl.store(values + batch * 512 + columns, source_value)


@triton.jit
def _merge_vectors(
    top,
    tail,
    negative_counts,
    output,
    total,
    tail_batch_stride,
    tail_row_stride,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    matrix = offsets // (512 * 512)
    element = offsets - matrix * 512 * 512
    row = element // 512
    column = element - row * 512
    negative = tl.load(negative_counts + matrix, mask=mask, other=0)
    tail_width: tl.constexpr = 512 - R
    from_negative = column < negative
    from_tail = (column >= negative) & (column < negative + tail_width)
    top_column = tl.where(from_negative, column, column - tail_width)
    tail_column = column - negative
    top_value = tl.load(
        top + matrix * 512 * R + row * R + top_column,
        mask=mask & ~from_tail & (top_column >= 0) & (top_column < R),
        other=0.0,
    )
    tail_value = tl.load(
        tail
        + matrix * tail_batch_stride
        + row * tail_row_stride
        + tail_column,
        mask=mask & from_tail,
        other=0.0,
    )
    tl.store(output + offsets, tl.where(from_tail, tail_value, top_value), mask=mask)


@torch.no_grad()
def merge(top, tail, top_values):
    batch = top.shape[0]
    values = torch.empty((batch, 512), device=top.device)
    counts = torch.empty((batch,), device=top.device, dtype=torch.int32)
    _merge_values[(batch,)](
        top_values, values, counts, R=RANK, num_warps=8, num_stages=1
    )
    vectors = torch.empty((batch, 512, 512), device=top.device)
    total = vectors.numel()
    _merge_vectors[(triton.cdiv(total, 1024),)](
        top,
        tail,
        counts,
        vectors,
        total,
        tail.stride(0),
        tail.stride(1),
        R=RANK,
        BLOCK=1024,
        num_warps=8,
        num_stages=1,
    )
    return vectors, values


@torch.no_grad()
def candidate(
    data: torch.Tensor, *, hybrid_solver=None, diagnose: bool = False
):
    global _LAST_RISK
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = sub.normalize_columns_(data @ data[:, :, :RANK])
        padded = torch.empty((batch, n, 320), device=data.device)
        padded[:, :, :RANK] = basis
        coordinates = torch.eye(n, device=data.device)
        padded[:, :, RANK:] = coordinates[:, RANK:320]
        complete = sub.mixed_qr_active(
            padded.contiguous(), complete=True, module=None
        )
        top = complete[:, :, :RANK]
        tail = complete[:, :, RANK:]
        projected = top.mT @ data @ top
        rotation, top_values = rank312.owned(projected)
        top = top @ rotation
        vectors, values = merge(top, tail, top_values)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram

        if diagnose:
            # Diagnostic only for the first screen: omitted tail columns own
            # zero eigenvalues, so A@tail directly bounds the lost-rank error.
            torch.set_float32_matmul_precision("highest")
            tail_residual = (data @ tail).abs().sum(dim=1).amax(dim=1)
            scale = data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
            ratio = tail_residual / (
                200.0 * 512.0 * torch.finfo(torch.float32).eps * scale
            )
            _LAST_RISK = ratio.detach()
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(enabled):
    sub.mixed_dense_fast = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.mixed_dense_fast = ORIGINAL


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def call(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_unified(data):
    captured = []

    def wrapper(matrix, *, hybrid_solver=None):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix, hybrid_solver=hybrid_solver)

    sub.mixed_dense_fast = wrapper
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub.mixed_dense_fast = ORIGINAL
    del output
    if len(captured) != 1:
        raise RuntimeError(f"capture count {len(captured)}")
    return captured[0]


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
    for function in (old, new, new, old):
        output = function()
        del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        base.append(row["old"])
        trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = mixed()
    unified = capture_unified(data)
    candidate_output = candidate(unified, diagnose=True)
    stage_checker = list(check_implementation(unified, candidate_output))
    risk = _LAST_RISK
    risk_stats = {
        "min": float(risk.amin().item()),
        "median": float(risk.median().item()),
        "max": float(risk.amax().item()),
        "above_0_90": int((risk > 0.90).sum().item()),
        "above_0_95": int((risk > 0.95).sum().item()),
        "above_1_00": int((risk > 1.00).sum().item()),
    }
    del candidate_output
    stage_timing = paired(
        lambda: ORIGINAL(unified), lambda: candidate(unified), pairs=20
    )
    full_output = call(data, True)
    full_checker = list(check_implementation(data, full_output))
    del full_output
    full_timing = (
        paired(
            lambda: call(data, False),
            lambda: call(data, True),
            pairs=24,
        )
        if full_checker[0]
        and stage_timing["paired_saving_median_ms"] >= 0.30
        else None
    )
    rotations = []
    if (
        full_timing is not None
        and full_timing["paired_saving_median_ms"] >= 0.50
        and full_timing["wins"] >= 18
    ):
        for rotation in (17, 5907, 99173, 20260703):
            rotated = mixed(rotation)
            output = call(rotated, True)
            rotations.append(
                {
                    "global_seed": rotation,
                    "checker": list(check_implementation(rotated, output)),
                }
            )
            del rotated, output
    result = {
        "experiment": "E995c pooled mixed512 adaptive rank312 screen",
        "submission_sha256": digest,
        "unified_shape": list(unified.shape),
        "stage_checker": stage_checker,
        "tail_risk": risk_stats,
        "stage_timing": stage_timing,
        "full_checker": full_checker,
        "full_timing": full_timing,
        "rotations": rotations,
        "decision": "PROMOTE_CANDIDATE" if (
            full_timing is not None
            and full_timing["paired_saving_median_ms"] >= 0.50
            and full_timing["wins"] >= 18
            and len(rotations) == 4
            and all(row["checker"][0] for row in rotations)
        ) else "NO_GO_PARENT_GATE",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
