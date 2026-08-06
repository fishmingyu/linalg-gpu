"""E1698: mask sparse-WY padding at the consumer instead of clearing it.

Add the per-column reflector block count to the existing Triton load mask.
This makes the implicit zero padding deterministic with no extra launch, then
retests E1695's profitable block_count<=8 pair schedule in the full parent.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import hashlib
import json
from pathlib import Path

import torch
import triton
import triton.language as tl

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1670_b32_reader_scoped_acquire as base
from research import e1695_b32_late_pair_hybrid as pair_asset


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1698_b32_pair8_masked_sparse_wy.json"
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024
ORIGINAL_BUILD = sub._e549_build_band32_sparse_wy1024
ROTATIONS = (17, 5907, 99173, 20260703, 1, 3, 42, 1234, 7777, 31337, 99991, 20260706)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def masked_sparse_wy_builder(reflectors, operators):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 1021 - window_id * 32
    column = high_column - rank
    active = column >= 0
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    block_count = (1022 - column + 31) // 32
    reflector_mask = (
        active[None, :]
        & (spatial_block < block_count[None, :])
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 1024)
    )
    address = (
        reflectors
        + batch * 1024 * 32 * 64
        + (column[None, :] * 32 + spatial_block) * 64
        + reflector_lane
    )
    vectors = tl.load(address, mask=reflector_mask, other=0.0)
    vectors16 = vectors.to(tl.float16)
    gram = tl.dot(tl.trans(vectors16), vectors16, out_dtype=tl.float32)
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
        weighted.to(tl.float16), tl.trans(vectors16),
        out_dtype=tl.float32,
    )
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    operator = tl.where(operator_row == operator_col, 1.0, 0.0) - product
    operator_base = (
        ((batch * 32 + window_id) * 32 + spatial_block) * 64 * 64
    )
    tl.store(
        operators + operator_base + operator_row * 64 + operator_col,
        operator,
    )


@contextmanager
def patched(mode):
    sub._e549_build_band32_sparse_wy1024 = (
        ORIGINAL_BUILD if mode == "production" else masked_sparse_wy_builder
    )
    sub._e549_band32_to_tridiagonal_n1024 = (
        (lambda matrix: pair_asset.chase(matrix, 8))
        if mode == "pair_mask" else ORIGINAL_CHASE
    )
    try:
        yield
    finally:
        sub._e549_build_band32_sparse_wy1024 = ORIGINAL_BUILD
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE


def parent(data, mode):
    with patched(mode):
        return sub.custom_kernel(data)


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = matrix_for()
    checks = {}
    for mode in ("production", "mask_only", "pair_mask"):
        checks[mode] = list(check_implementation(data, parent(data, mode)))
    timings = {}
    if all(row[0] for row in checks.values()):
        timings["mask_only"] = base.paired(
            lambda: parent(data, "production"),
            lambda: parent(data, "mask_only"),
            pairs=64,
        )
        timings["pair_mask"] = base.paired(
            lambda: parent(data, "production"),
            lambda: parent(data, "pair_mask"),
            pairs=64,
        )
    rotations = []
    pair_timing = timings.get("pair_mask")
    if (
        pair_timing is not None
        and pair_timing["paired_saving_median_ms"] >= 0.02
    ):
        for rotation in ROTATIONS:
            rotated = matrix_for(rotation)
            rotations.append({
                "rotation": rotation,
                "checker": list(check_implementation(
                    rotated, parent(rotated, "pair_mask")
                )),
            })
            print(json.dumps(rotations[-1]), flush=True)
    result = {
        "experiment": "E1698 B32 pair<=8 plus masked sparse-WY",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "checks": checks,
        "timings": timings,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if pair_timing is not None
            and pair_timing["paired_saving_median_ms"] >= 0.02
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
