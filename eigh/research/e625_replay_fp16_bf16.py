"""Evaluate fused FP16/BF16 sparse-WY replay under the post-polar schedule."""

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
def _replay_low_kernel(
    q, operators, block_cols: tl.constexpr, use_bf16: tl.constexpr
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 1024
    q_base = batch * 1024 * 1024
    rr = local_row[:, None]
    rc = local_row[None, :]
    for window_id in tl.range(0, 32):
        high_column = 1021 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (1024 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            operator_base = (
                (batch * 32 + window_id) * 32 + spatial_block
            ) * 64 * 64
            operator = tl.load(operators + operator_base + rr * 64 + rc)
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 1024)
            tile = tl.load(
                q + q_base + rows[:, None] * 1024 + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :], other=0.0,
            )
            if use_bf16:
                tile = tl.dot(
                    operator.to(tl.bfloat16), tile.to(tl.bfloat16),
                    out_dtype=tl.float32,
                )
            else:
                tile = tl.dot(
                    operator.to(tl.float16), tile.to(tl.float16),
                    out_dtype=tl.float32,
                )
            tl.store(
                q + q_base + rows[:, None] * 1024 + columns[None, :], tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def replay(vectors: torch.Tensor, reflectors: torch.Tensor, use_bf16: bool):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64), device=vectors.device, dtype=torch.float32
    )
    sub._e549_build_band32_sparse_wy1024[(batch, 32, 32)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    _replay_low_kernel[(batch, 32)](
        output, operators, block_cols=32, use_bf16=use_bf16,
        num_warps=2, num_stages=1,
    )
    return output


@contextlib.contextmanager
def patched(mode: str):
    if mode == "production":
        function = ORIGINAL
    else:
        function = lambda vectors, reflectors: replay(
            vectors, reflectors, mode == "bf16"
        )
    sub._e549_sparse_wy1024_replay = function
    try:
        yield
    finally:
        sub._e549_sparse_wy1024_replay = ORIGINAL


def run(matrix: torch.Tensor, mode: str):
    with patched(mode):
        return sub._e549_owned_exact1024(matrix)


def timed(function, repeats=8):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = data[exact_mask(data)].contiguous()
    passing = []
    for mode in ("production", "fp16", "bf16"):
        median, samples = timed(lambda m=mode: run(exact, m))
        output = run(exact, mode)
        check = check_implementation(exact, output)
        print(
            f"mode={mode} median={median:.6f} samples={samples} check={check}",
            flush=True,
        )
        if mode != "production" and check[0]:
            passing.append(mode)
    for mode in passing:
        for global_seed in (17, 5907, 99173, 20260703):
            declared = _combine(770002, global_seed)
            rotated = generate_input(
                60, 1024, 2, benchmark_input_seed(declared), "mixed"
            )
            local = rotated[exact_mask(rotated)].contiguous()
            print(
                f"mode={mode} rotation={global_seed} "
                f"check={check_implementation(local, run(local, mode))}",
                flush=True,
            )


if __name__ == "__main__":
    main()
