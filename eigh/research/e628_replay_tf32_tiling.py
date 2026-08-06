"""Retune H64 replay tiles after moving from TF32x3 to single TF32."""

from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path
import statistics

import torch
import triton

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.bw483_tridiag40_split4_audit import exact_mask
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "a5ac90f1a3a1e519d0f7d17c765ffccd70288b6cbcb180d8cf70bb8a08256177"
ORIGINAL = sub._e549_sparse_wy1024_replay


@torch.no_grad()
def replay(vectors: torch.Tensor, reflectors: torch.Tensor, cols: int, warps: int):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64), device=vectors.device, dtype=torch.float32
    )
    sub._e549_build_band32_sparse_wy1024[
        (batch, sub._E549_ACTIVE_SPARSE_WY_OPERATORS)
    ](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    sub._e549_band32_sparse_wy1024_replay[
        (batch, triton.cdiv(1024, cols))
    ](
        output, operators, block_cols=cols,
        num_warps=warps, num_stages=1,
    )
    return output


@contextlib.contextmanager
def patched(cols: int, warps: int):
    sub._e549_sparse_wy1024_replay = (
        lambda vectors, reflectors: replay(vectors, reflectors, cols, warps)
    )
    try:
        yield
    finally:
        sub._e549_sparse_wy1024_replay = ORIGINAL


def run(matrix: torch.Tensor, config: tuple[int, int]):
    with patched(*config):
        return sub._e549_owned_exact1024(matrix)


def timed(function, repeats=8):
    function(); torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(begin.elapsed_time(end)); del output
    return statistics.median(samples), samples


def parent(data: torch.Tensor, config: tuple[int, int]):
    with patched(*config):
        return sub.custom_kernel(data)


def paired_parent(data: torch.Tensor, config: tuple[int, int], pairs=24):
    production = (32, 2)
    parent(data, production); parent(data, config); torch.cuda.synchronize()
    old, new, savings = [], [], []
    for pair in range(pairs):
        order = (production, config) if pair % 2 == 0 else (config, production)
        local = {}
        for selected in order:
            clear_l2_cache()
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            begin.record(); output = parent(data, selected)
            end.record(); end.synchronize()
            value = begin.elapsed_time(end)
            (old if selected == production else new).append(value)
            local[selected] = value
            del output
        savings.append(local[production] - local[config])
    return {
        "production": statistics.median(old),
        "candidate": statistics.median(new),
        "saving": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "old": old, "new": new,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    exact = data[exact_mask(data)].contiguous()
    configs = (
        (16, 1), (16, 2), (16, 4),
        (32, 1), (32, 2), (32, 4),
        (64, 2), (64, 4), (64, 8),
        (128, 4), (128, 8),
    )
    for config in configs:
        try:
            median, samples = timed(lambda c=config: run(exact, c))
            output = run(exact, config)
            check = check_implementation(exact, output)
            print(
                f"cols={config[0]} warps={config[1]} median={median:.6f} "
                f"samples={samples} check={check}", flush=True,
            )
        except Exception as error:
            torch.cuda.synchronize()
            print(
                f"cols={config[0]} warps={config[1]} ERROR "
                f"{type(error).__name__}: {error}", flush=True,
            )
    winner = (64, 2)
    production_output = run(exact, (32, 2))
    winner_output = run(exact, winner)
    print(
        f"winner_bitwise_q={torch.equal(production_output[0], winner_output[0])} "
        f"winner_bitwise_l={torch.equal(production_output[1], winner_output[1])}",
        flush=True,
    )
    for global_seed in (17, 5907, 99173, 20260703):
        declared = _combine(770002, global_seed)
        rotated = generate_input(
            60, 1024, 2, benchmark_input_seed(declared), "mixed"
        )
        output = parent(rotated, winner)
        print(
            f"rotation={global_seed} "
            f"check={check_implementation(rotated, output)}", flush=True,
        )
    print(f"parent_paired={paired_parent(data, winner)}", flush=True)


if __name__ == "__main__":
    main()
