"""Test low-precision sparse-WY replay plus high-precision polar refinement."""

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
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "e32721d57d742e5df45f1cad3a6ed5e6a80bfee4cb3a7246864b3ecdcb324e64"
ORIGINAL = sub._e549_sparse_wy1024_replay


@triton.jit
def _replay_tf32_kernel(q, operators, block_cols: tl.constexpr):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 1024
    q_base = batch * 1024 * 1024
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    for window_id in tl.range(0, 32):
        high_column = 1021 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (1024 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            operator_base = (
                (batch * 32 + window_id) * 32 + spatial_block
            ) * 64 * 64
            operator = tl.load(
                operators + operator_base
                + operator_row * 64 + operator_col
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 1024)
            tile = tl.load(
                q + q_base + rows[:, None] * 1024 + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :], other=0.0,
            )
            tile = tl.dot(operator, tile, input_precision="tf32")
            tl.store(
                q + q_base + rows[:, None] * 1024 + columns[None, :], tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def replay_tf32(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64), device=vectors.device, dtype=torch.float32
    )
    sub._e549_build_band32_sparse_wy1024[(batch, 32, 32)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    _replay_tf32_kernel[(batch, 32)](
        output, operators, block_cols=32, num_warps=2, num_stages=1
    )
    return output


@torch.no_grad()
def replay_tf32_polar(vectors: torch.Tensor, reflectors: torch.Tensor):
    output = replay_tf32(vectors, reflectors)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    identity = torch.eye(1024, device=output.device).expand(
        output.shape[0], -1, -1
    )
    for _ in range(2):
        output = 0.5 * output @ (3.0 * identity - output.mT @ output)
    torch.set_float32_matmul_precision(previous)
    return output


@contextlib.contextmanager
def patched(function):
    sub._e549_sparse_wy1024_replay = function
    try:
        yield
    finally:
        sub._e549_sparse_wy1024_replay = ORIGINAL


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


def parent(data: torch.Tensor, candidate: bool):
    with patched(replay_tf32_polar if candidate else ORIGINAL):
        return sub.custom_kernel(data)


def paired_parent(data: torch.Tensor, pairs=24):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    production, candidate, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for selected in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record()
            output = parent(data, selected)
            end.record()
            end.synchronize()
            value = begin.elapsed_time(end)
            (candidate if selected else production).append(value)
            local[selected] = value
            del output
        savings.append(local[False] - local[True])
    return {
        "production": statistics.median(production),
        "candidate": statistics.median(candidate),
        "paired_saving": statistics.median(savings),
        "candidate_faster": sum(value > 0 for value in savings),
        "production_samples": production,
        "candidate_samples": candidate,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = data[exact_mask(data)].contiguous()
    for name, function in (
        ("production", ORIGINAL),
        ("tf32", replay_tf32),
        ("tf32_polar2", replay_tf32_polar),
    ):
        with patched(function):
            median, samples = timed(lambda: sub._e549_owned_exact1024(exact))
            output = sub._e549_owned_exact1024(exact)
        print(
            f"{name} median={median:.6f} samples={samples} "
            f"check={check_implementation(exact, output)}", flush=True
        )
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770002, global_seed)
        rotated = generate_input(
            60, 1024, 2, benchmark_input_seed(declared), "mixed"
        )
        output = parent(rotated, True)
        print(
            f"rotation={global_seed} check={check_implementation(rotated, output)}",
            flush=True,
        )
        del rotated, output
    print(f"parent_paired={paired_parent(data)}", flush=True)


if __name__ == "__main__":
    main()
