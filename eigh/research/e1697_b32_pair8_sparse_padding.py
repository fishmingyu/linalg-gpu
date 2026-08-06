"""E1697: deterministic sparse-WY padding for E1695's late pair schedule.

The sparse-WY builder deliberately uses the earliest column in each 32-column
window to choose a common spatial-block limit.  Later columns can therefore
read one partial reflector block beyond their own block count.  Production
usually sees zeroed allocator contents there; changing B32 scheduling exposed
that hidden assumption.  Zero exactly those addresses (about 16K floats per
matrix), not the 1024x32x64 reflector allocation.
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
from research.e1661_b32_prefix_producer_overlap import difference
from research import e1695_b32_late_pair_hybrid as pair_asset


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1697_b32_pair8_sparse_padding.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
ROTATIONS = (17, 5907, 99173, 20260703, 1, 3, 42, 1234, 7777, 31337, 99991, 20260706)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def zero_sparse_padding_kernel(reflectors):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2
    local_row = tl.arange(0, 64)[:, None]
    rank = tl.arange(0, 32)[None, :]
    high_column = 1021 - window_id * 32
    column = high_column - rank
    reflector_lane = local_row - (31 - rank)
    support = column + 1 + spatial_block * 32
    block_count = (1022 - column + 31) // 32
    builder_mask = (
        (column >= 0)
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 1024)
    )
    padding = spatial_block >= block_count
    address = (
        reflectors
        + batch * 1024 * 32 * 64
        + (column * 32 + spatial_block) * 64
        + reflector_lane
    )
    tl.store(address, 0.0, mask=builder_mask & padding)


def zero_padding(reflectors):
    zero_sparse_padding_kernel[(
        reflectors.shape[0], sub._E549_ACTIVE_SPARSE_WY_OPERATORS
    )](reflectors, num_warps=2, num_stages=1)


@torch.no_grad()
def chase(matrix, candidate):
    output, reflectors = pair_asset.chase(
        matrix, 8 if candidate else None
    )
    if candidate:
        zero_padding(reflectors)
    return output, reflectors


@contextmanager
def patched(candidate):
    sub._e549_band32_to_tridiagonal_n1024 = (
        (lambda matrix: chase(matrix, True)) if candidate else ORIGINAL
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def parent(data, candidate):
    with patched(candidate):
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
    band = base.assets.common_band()
    reference = chase(band.clone(), False)
    trial = chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference, trial)
    stage_ab = base.paired(
        lambda: chase(band.clone(), False),
        lambda: chase(band.clone(), True),
        pairs=48,
    )
    data = matrix_for()
    output = parent(data, True)
    parent_checker = list(check_implementation(data, output))
    parent_ab = None
    rotations = []
    if parent_checker[0]:
        parent_ab = base.paired(
            lambda: parent(data, False),
            lambda: parent(data, True),
            pairs=48,
        )
    if (
        parent_ab is not None
        and parent_ab["paired_saving_median_ms"] >= 0.02
    ):
        for rotation in ROTATIONS:
            rotated = matrix_for(rotation)
            rotations.append({
                "rotation": rotation,
                "checker": list(check_implementation(
                    rotated, parent(rotated, True)
                )),
            })
            print(json.dumps(rotations[-1]), flush=True)
    result = {
        "experiment": "E1697 B32 pair<=8 plus sparse-WY padding",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality_on_produced_region": equality,
        "stage_ab": stage_ab,
        "parent_checker": parent_checker,
        "parent_ab": parent_ab,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.02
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
