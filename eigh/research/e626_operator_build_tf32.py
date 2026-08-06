"""Test TF32x1 construction of fixed H64 replay operators."""

from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw483_tridiag40_split4_audit import exact_mask


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "b1430d2f008f87e4001a207d3de4674ab648c4580322708f0cb6e62a735900fb"
ORIGINAL = sub._e549_sparse_wy1024_replay


@triton.jit
def _build_operator_tf32(reflectors, operators):
    batch = tl.program_id(0)
    window_id = tl.program_id(1)
    spatial_block = tl.program_id(2)
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 1021 - window_id * 32
    column = high_column - rank
    block_count = (1024 - column - 2 + 31) // 32
    active = (column >= 0) & (spatial_block < block_count)
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    mask = (
        active[None, :] & (reflector_lane >= 0)
        & (reflector_lane < 32) & (support + reflector_lane < 1024)
    )
    address = (
        reflectors + batch * 1024 * 32 * 64
        + (column[None, :] * 32 + spatial_block) * 64 + reflector_lane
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
                triangular * gram_column[None, :], 0.0,
            ), axis=1,
        )
        triangular = tl.where(
            (col == current_column) & (row < current_column),
            (-2.0 * overlap)[:, None], triangular,
        )
    weighted = tl.dot(
        vectors, tl.trans(triangular), input_precision="tf32"
    )
    product = tl.dot(
        weighted, tl.trans(vectors), input_precision="tf32"
    )
    operator = tl.where(
        local_row[:, None] == local_row[None, :], 1.0, 0.0
    ) - product
    base = ((batch * 32 + window_id) * 32 + spatial_block) * 64 * 64
    tl.store(
        operators + base + local_row[:, None] * 64 + local_row[None, :],
        operator,
    )


@torch.no_grad()
def candidate_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64), device=vectors.device, dtype=torch.float32
    )
    _build_operator_tf32[(batch, 32, 32)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    sub._e549_band32_sparse_wy1024_replay[(batch, 32)](
        output, operators, block_cols=32, num_warps=2, num_stages=1
    )
    return output


@contextlib.contextmanager
def patched(enabled: bool):
    sub._e549_sparse_wy1024_replay = candidate_replay if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_sparse_wy1024_replay = ORIGINAL


def run(matrix: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub._e549_owned_exact1024(matrix)


def timed(function, repeats=10):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end)); del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = data[exact_mask(data)].contiguous()
    for enabled in (False, True):
        median, samples = timed(lambda e=enabled: run(exact, e))
        output = run(exact, enabled)
        print(
            f"candidate={enabled} median={median:.6f} samples={samples} "
            f"check={check_implementation(exact, output)}", flush=True,
        )
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770002, global_seed)
        rotated = generate_input(
            60, 1024, 2, benchmark_input_seed(declared), "mixed"
        )
        local = rotated[exact_mask(rotated)].contiguous()
        print(
            f"rotation={global_seed} "
            f"check={check_implementation(local, run(local, True))}", flush=True,
        )


if __name__ == "__main__":
    main()
