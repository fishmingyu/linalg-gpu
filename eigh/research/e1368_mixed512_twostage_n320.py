"""E1368: replace projected n320 one-stage EVD by dense->B32->tri EVD.

This is an algorithmic screen, not a production patch.  It reuses the current
compact dense-to-band panels, specializes the proven cluster2 B32 chase to
n320, feeds the existing n320 tridiagonal eigensolver, and applies both WY
backtransforms.
"""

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
OUTPUT = ROOT / "results/e1368_mixed512_twostage_n320.json"
CHASE_NAME = "e1368_band32_n320_cluster2"
N = 320
WINDOWS = 10
OPERATOR_COUNT = WINDOWS * (WINDOWS + 1) // 2
ORIGINAL_EIGH320 = sub.owned_eigh_n320


def build_chase():
    source = sub._e150_n352_cluster2_source()
    source = source.replace("constexpr int n = 352;", "constexpr int n = 320;")
    source = source.replace("constexpr int max_blocks = 11;", "constexpr int max_blocks = 10;")
    source = source.replace(sub._E150_N352_CLUSTER2_NAME, CHASE_NAME)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, CHASE_NAME), CHASE_NAME)


CHASE = build_chase()


@triton.jit
def _extract_tridiagonal(matrix, diagonal, off_diagonal, n: tl.constexpr):
    batch = tl.program_id(0)
    index = tl.arange(0, 512)
    mask = index < n
    base = batch * n * n
    diagonal_value = tl.load(
        matrix + base + index * n + index, mask=mask, other=0.0
    )
    off_value = tl.load(
        matrix + base + (index + 1) * n + index,
        mask=index + 1 < n,
        other=0.0,
    )
    tl.store(diagonal + batch * n + index, diagonal_value, mask=mask)
    tl.store(off_diagonal + batch * n + index, off_value, mask=mask)


@triton.jit
def _build_sparse_wy320(reflectors, operators):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 317 - window_id * 32
    column = high_column - rank
    active = column >= 0
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 320)
    )
    address = (
        reflectors
        + batch * 320 * 10 * 64
        + (column[None, :] * 10 + spatial_block) * 64
        + reflector_lane
    )
    vectors = tl.load(address, mask=mask, other=0.0)
    gram = tl.dot(tl.trans(vectors), vectors, input_precision="ieee")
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
    weighted = tl.dot(vectors, tl.trans(triangular), input_precision="tf32x3")
    product = tl.dot(weighted, tl.trans(vectors), input_precision="tf32x3")
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    operator = tl.where(operator_row == operator_col, 1.0, 0.0) - product
    base = (batch * 55 + packed_id) * 64 * 64
    tl.store(operators + base + operator_row * 64 + operator_col, operator)


@triton.jit
def _sparse_wy320_replay(q, operators):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    columns = column_tile * 64 + tl.arange(0, 64)
    column_mask = columns < 320
    q_base = batch * 320 * 320
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    for window_id in tl.static_range(0, 10):
        high_column = 317 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (320 - low_column - 2 + 31) // 32
        first_operator = window_id * (window_id + 1) // 2
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            operator = tl.load(
                operators
                + (batch * 55 + first_operator + spatial_block)
                * 64
                * 64
                + operator_row * 64
                + operator_col
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 320)
            address = q + q_base + rows[:, None] * 320 + columns[None, :]
            tile = tl.load(
                address,
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            operator16 = operator.to(tl.float16)
            tile16 = tile.to(tl.float16)
            transformed = tl.dot(operator16, tile16, out_dtype=tl.float32)
            tile_residual = (tile - tile16.to(tl.float32)).to(tl.float16)
            transformed += tl.dot(
                operator16, tile_residual, out_dtype=tl.float32
            )
            operator_residual = (
                operator - operator16.to(tl.float32)
            ).to(tl.float16)
            transformed += tl.dot(
                operator_residual, tile16, out_dtype=tl.float32
            )
            tl.store(
                address,
                transformed,
                mask=row_mask[:, None] & column_mask[None, :],
            )


def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], N, WINDOWS, 64),
        device=matrix.device,
        dtype=matrix.dtype,
    )
    CHASE.launch(
        (matrix.shape[0] * 2, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def tridiagonal_solve(matrix):
    batch = matrix.shape[0]
    diagonal = torch.empty((batch, N), device=matrix.device)
    off_diagonal = torch.empty_like(diagonal)
    _extract_tridiagonal[(batch,)](
        matrix, diagonal, off_diagonal, n=N, num_warps=8, num_stages=1
    )
    vectors = torch.empty_like(matrix)
    values = torch.empty_like(diagonal)
    timers = torch.ones((batch, 5), device=matrix.device, dtype=torch.int64)
    sub._e147_solve320_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (matrix, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return vectors, values


def sparse_replay(vectors, reflectors):
    operators = torch.empty(
        (vectors.shape[0], OPERATOR_COUNT, 64, 64),
        device=vectors.device,
        dtype=vectors.dtype,
    )
    _build_sparse_wy320[(vectors.shape[0], OPERATOR_COUNT)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    _sparse_wy320_replay[(vectors.shape[0], 5)](
        output, operators, num_warps=4, num_stages=1
    )
    return output


@torch.no_grad()
def two_stage(matrix, *, symmetric_update=False, precision="tf32x3"):
    reduced, panels = sub.dense_to_band32(
        matrix,
        precision=precision,
        save_panels=True,
        symmetric_update=symmetric_update,
    )
    tridiagonal, reflectors = chase(reduced)
    vectors, values = tridiagonal_solve(tridiagonal)
    vectors = sparse_replay(vectors, reflectors)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    return vectors, values


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, pairs=20):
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


def capture_projected(data):
    captured = []
    def wrapper(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL_EIGH320(matrix)
    sub.owned_eigh_n320 = wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub.owned_eigh_n320 = ORIGINAL_EIGH320
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} projected calls")
    return output, captured[0]


@contextmanager
def patched(config):
    if config is None:
        sub.owned_eigh_n320 = ORIGINAL_EIGH320
    else:
        symmetric_update, precision = config
        sub.owned_eigh_n320 = lambda matrix: two_stage(
            matrix, symmetric_update=symmetric_update, precision=precision
        )
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL_EIGH320


def parent(data, config):
    with patched(config):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    baseline_parent, projected = capture_projected(data)
    baseline_leaf = ORIGINAL_EIGH320(projected)
    variants = []
    for config in ((False, "tf32x3"), (True, "tf32x3")):
        label = f"symmetric={config[0]}_{config[1]}"
        try:
            candidate_leaf = two_stage(
                projected, symmetric_update=config[0], precision=config[1]
            )
            leaf_checker = list(check_implementation(projected, candidate_leaf))
            leaf_timing = paired(
                lambda: ORIGINAL_EIGH320(projected),
                lambda c=config: two_stage(
                    projected, symmetric_update=c[0], precision=c[1]
                ),
                16,
            )
            if leaf_checker[0] and leaf_timing["paired_saving_median_ms"] > 0.2:
                trial_parent = parent(data, config)
                parent_checker = list(check_implementation(data, trial_parent))
                parent_timing = paired(
                    lambda: parent(data, None),
                    lambda c=config: parent(data, c),
                    20,
                ) if parent_checker[0] else None
            else:
                parent_checker = None
                parent_timing = None
            error = None
            differences = {
                "q_max_abs": float((baseline_leaf[0] - candidate_leaf[0]).abs().amax()),
                "l_max_abs": float((baseline_leaf[1] - candidate_leaf[1]).abs().amax()),
            }
        except Exception as exception:
            torch.cuda.synchronize()
            leaf_checker = [False, f"{type(exception).__name__}: {exception}"]
            leaf_timing = None
            parent_checker = None
            parent_timing = None
            differences = None
            error = repr(exception)
        row = {
            "label": label,
            "config": list(config),
            "leaf_checker": leaf_checker,
            "leaf_timing": leaf_timing,
            "parent_checker": parent_checker,
            "parent_timing": parent_timing,
            "differences": differences,
            "error": error,
        }
        variants.append(row)
        print(json.dumps(row), flush=True)
    valid = [row for row in variants if row["parent_timing"]]
    best = max(valid, key=lambda row: row["parent_timing"]["paired_saving_median_ms"]) if valid else None
    result = {
        "experiment": "E1368 mixed512 projected n320 two-stage EVD",
        "submission_sha256": digest,
        "projected_shape": list(projected.shape),
        "baseline_parent_checker": list(check_implementation(data, baseline_parent)),
        "baseline_leaf_checker": list(check_implementation(projected, baseline_leaf)),
        "variants": variants,
        "best": best,
        "kill_criteria": "stop if leaf is invalid or saves <0.2 ms; promote only if full parent saves >=0.3 ms",
        "decision": (
            "CONTINUE_ROTATIONS"
            if best and best["parent_checker"][0]
            and best["parent_timing"]["paired_saving_median_ms"] >= 0.3
            and best["parent_timing"]["wins"] >= 16
            else "NO_GO"
        ),
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
