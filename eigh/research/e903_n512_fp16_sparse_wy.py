"""E903: cast-free FP16 screens for the live mixed512 sparse-WY replay.

The experiment captures the exact batch51 replay wave from the E902 parent,
then compares two tensor-core-friendly associations:

* direct3: retain compact-WY T but cast V/T/Q in registers for three FP16
  tensor dots with FP32 accumulation;
* h64: build H = I - V T^T V^T once per active sparse block, store H in
  FP16, and replay it with one FP16 tensor dot per output tile.

Nothing in submission.py is modified.  Parent checks are performed through a
temporary Python-level patch of the replay helper.
"""

from __future__ import annotations

import argparse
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


EXPECTED_HASH = "e66a53601423f7927b0136162b7a44c89dda6409bf235327e1af93dc51b3a659"
ACTIVE_PAIRS = 16 * 17 // 2
ORIGINAL_REPLAY = sub._e243_band32_sparse_wy_replay


@triton.jit
def _direct3_fp16_replay_kernel(q, reflectors, factors,
                                block_cols: tl.constexpr):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 512
    q_base = batch * 512 * 512

    for window_id in tl.range(0, 16):
        high_column = 509 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (512 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
            column = high_column - rank
            block_count = (512 - column - 2 + 31) // 32
            active = (column >= 0) & (spatial_block < block_count)
            union_start = high_column - 30 + spatial_block * 32
            reflector_lane = local_row[:, None] - (31 - rank[None, :])
            support = column[None, :] + 1 + spatial_block * 32
            reflector_mask = (
                active[None, :]
                & (reflector_lane >= 0)
                & (reflector_lane < 32)
                & (support + reflector_lane < 512)
            )
            vectors = tl.load(
                reflectors
                + batch * 512 * 16 * 64
                + (column[None, :] * 16 + spatial_block) * 64
                + reflector_lane,
                mask=reflector_mask,
                other=0.0,
            )
            factor_base = (
                (batch * 16 + window_id) * 16 + spatial_block
            ) * 32 * 32
            factor_row = rank[:, None]
            factor_col = rank[None, :]
            triangular = tl.load(
                factors + factor_base + factor_row * 32 + factor_col
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 512)
            address = q + q_base + rows[:, None] * 512 + columns[None, :]
            tile = tl.load(
                address,
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            vectors16 = vectors.to(tl.float16)
            projection = tl.dot(
                tl.trans(vectors16),
                tile.to(tl.float16),
                out_dtype=tl.float32,
            )
            transformed = tl.dot(
                tl.trans(triangular.to(tl.float16)),
                projection.to(tl.float16),
                out_dtype=tl.float32,
            )
            update = tl.dot(
                vectors16,
                transformed.to(tl.float16),
                out_dtype=tl.float32,
            )
            tl.store(
                address,
                tile - update,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@triton.jit
def _h64_fp16_builder(reflectors, operators):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 509 - window_id * 32
    column = high_column - rank
    active = column >= 0
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    reflector_mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 512)
    )
    vectors = tl.load(
        reflectors
        + batch * 512 * 16 * 64
        + (column[None, :] * 16 + spatial_block) * 64
        + reflector_lane,
        mask=reflector_mask,
        other=0.0,
    )
    vectors16 = vectors.to(tl.float16)
    gram = tl.dot(
        tl.trans(vectors16), vectors16, out_dtype=tl.float32
    )
    row = rank[:, None]
    col = rank[None, :]
    triangular = tl.where(
        (row == col) & active[:, None], 2.0, 0.0
    ).to(tl.float32)
    for current_column in tl.static_range(1, 32):
        gram_column = tl.sum(
            tl.where(col == current_column, gram, 0.0), axis=1
        )
        overlap = tl.sum(
            tl.where(
                col < current_column,
                triangular * gram_column[None, :],
                0.0,
            ),
            axis=1,
        )
        triangular = tl.where(
            (col == current_column) & (row < current_column),
            (-2.0 * overlap)[:, None],
            triangular,
        )
    weighted = tl.dot(
        vectors16,
        tl.trans(triangular.to(tl.float16)),
        out_dtype=tl.float32,
    )
    product = tl.dot(
        weighted.to(tl.float16),
        tl.trans(vectors16),
        out_dtype=tl.float32,
    )
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    operator = tl.where(operator_row == operator_col, 1.0, 0.0) - product
    operator_base = (batch * 136 + packed_id) * 64 * 64
    tl.store(
        operators + operator_base + operator_row * 64 + operator_col,
        operator,
    )


@triton.jit
def _h64_fp16_replay_kernel(q, operators, block_cols: tl.constexpr):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 512
    q_base = batch * 512 * 512
    op_row = local_row[:, None]
    op_col = local_row[None, :]

    for window_id in tl.range(0, 16):
        high_column = 509 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (512 - low_column - 2 + 31) // 32
        first = window_id * (window_id + 1) // 2
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            packed_id = first + spatial_block
            operator = tl.load(
                operators
                + (batch * 136 + packed_id) * 64 * 64
                + op_row * 64
                + op_col
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 512)
            address = q + q_base + rows[:, None] * 512 + columns[None, :]
            tile = tl.load(
                address,
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            transformed = tl.dot(
                operator,
                tile.to(tl.float16),
                out_dtype=tl.float32,
            )
            tl.store(
                address,
                transformed,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def direct3_replay(vectors, reflectors, *, block_cols=32, warps=4):
    batch = vectors.shape[0]
    factors = torch.empty(
        (batch, 16, 16, 32, 32), device=vectors.device, dtype=torch.float32
    )
    sub._e243_build_band32_sparse_wy_kernel[(batch, 16, 16)](
        reflectors, factors, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    _direct3_fp16_replay_kernel[(batch, triton.cdiv(512, block_cols))](
        output,
        reflectors,
        factors,
        block_cols=block_cols,
        num_warps=warps,
        num_stages=1,
    )
    return output


@torch.no_grad()
def h64_replay(vectors, reflectors, *, block_cols=64, warps=4):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, ACTIVE_PAIRS, 64, 64),
        device=vectors.device,
        dtype=torch.float16,
    )
    _h64_fp16_builder[(batch, ACTIVE_PAIRS)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    _h64_fp16_replay_kernel[(batch, triton.cdiv(512, block_cols))](
        output,
        operators,
        block_cols=block_cols,
        num_warps=warps,
        num_stages=1,
    )
    return output


@torch.no_grad()
def polar_repair(vectors, *, steps, precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        output = vectors
        for _ in range(steps):
            gram = output.mT @ output
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            output = output @ gram
        return output
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def h64_polar_replay(vectors, reflectors, *, steps, precision):
    output = h64_replay(vectors, reflectors, block_cols=64, warps=4)
    return polar_repair(output, steps=steps, precision=precision)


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


def paired(functions, pairs):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    for pair in range(pairs):
        names = tuple(functions)
        if pair & 1:
            names = tuple(reversed(names))
        for name in names:
            samples[name].append(elapsed(functions[name]))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return {"samples_ms": samples, "median_ms": medians}


@torch.no_grad()
def capture_live_wave(data):
    captures = []

    def wrapper(vectors, reflectors):
        captures.append((vectors.detach().clone(), reflectors.detach().clone()))
        return ORIGINAL_REPLAY(vectors, reflectors)

    sub._e243_band32_sparse_wy_replay = wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._e243_band32_sparse_wy_replay = ORIGINAL_REPLAY
    torch.cuda.synchronize()
    checker = check_implementation(data, output)
    if len(captures) != 1 or captures[0][0].shape != (51, 512, 512):
        raise RuntimeError(f"unexpected live calls: {[x[0].shape for x in captures]}")
    return captures[0], checker


@contextmanager
def patched(replay):
    sub._e243_band32_sparse_wy_replay = replay
    try:
        yield
    finally:
        sub._e243_band32_sparse_wy_replay = ORIGINAL_REPLAY


def parent(data, replay):
    with patched(replay):
        return sub.custom_kernel(data)


def ortho_score(vectors):
    batch, n, _ = vectors.shape
    gram = vectors.double().mT @ vectors.double()
    gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
    residual = gram.abs().sum(dim=1).amax(dim=1)
    return {
        "max": float(residual.max()),
        "median": float(residual.median()),
        "scaled_max": float(
            (residual / (torch.finfo(torch.float32).eps * n)).max()
        ),
    }


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=8)
    parser.add_argument("--parent-pairs", type=int, default=4)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    (vectors, reflectors), capture_checker = capture_live_wave(data)
    variants = {
        "production": lambda q, r: ORIGINAL_REPLAY(q, r),
        "direct3_c16_w2": lambda q, r: direct3_replay(q, r, block_cols=16, warps=2),
        "direct3_c32_w4": lambda q, r: direct3_replay(q, r, block_cols=32, warps=4),
        "direct3_c64_w4": lambda q, r: direct3_replay(q, r, block_cols=64, warps=4),
        "h64_c32_w4": lambda q, r: h64_replay(q, r, block_cols=32, warps=4),
        "h64_c64_w4": lambda q, r: h64_replay(q, r, block_cols=64, warps=4),
        "h64_c64_w8": lambda q, r: h64_replay(q, r, block_cols=64, warps=8),
        "h64_polar1_high": lambda q, r: h64_polar_replay(
            q, r, steps=1, precision="high"
        ),
        "h64_polar1_highest": lambda q, r: h64_polar_replay(
            q, r, steps=1, precision="highest"
        ),
        "h64_polar2_high": lambda q, r: h64_polar_replay(
            q, r, steps=2, precision="high"
        ),
    }
    # Compile all variants before any timing.
    stage_outputs = {name: fn(vectors, reflectors) for name, fn in variants.items()}
    torch.cuda.synchronize()
    production = stage_outputs["production"]
    stage_quality = {}
    for name, output in stage_outputs.items():
        difference = (output - production).abs()
        stage_quality[name] = {
            "max_abs_difference": float(difference.max()),
            "mean_abs_difference": float(difference.mean()),
            "orthogonality": ortho_score(output),
        }
    stage_timing = paired(
        {name: lambda fn=fn: fn(vectors, reflectors) for name, fn in variants.items()},
        args.pairs,
    )

    ranked = sorted(
        (name for name in variants if name != "production"),
        key=lambda name: stage_timing["median_ms"][name],
    )
    parent_variants = {
        "production": variants["production"],
        "h64_polar1_high": variants["h64_polar1_high"],
        "h64_polar1_highest": variants["h64_polar1_highest"],
        "h64_polar2_high": variants["h64_polar2_high"],
    }
    parent_checks = {}
    for name, replay in parent_variants.items():
        output = parent(data, replay)
        torch.cuda.synchronize()
        parent_checks[name] = list(check_implementation(data, output))
        del output
    parent_timing = paired(
        {
            name: lambda replay=replay: parent(data, replay)
            for name, replay in parent_variants.items()
        },
        args.parent_pairs,
    )
    result = {
        "experiment": "E903 live mixed512 FP16 sparse-WY screens",
        "submission_sha256": observed,
        "capture_checker": list(capture_checker),
        "captured_shape": list(vectors.shape),
        "stage_quality": stage_quality,
        "stage_timing": stage_timing,
        "parent_checks": parent_checks,
        "parent_timing": parent_timing,
        "ranked_candidates": ranked,
    }
    print(json.dumps(result, indent=2), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
