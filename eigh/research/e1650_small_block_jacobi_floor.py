"""E1650: local-EVD and block-apply floors for n176/n352 block Jacobi."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from utils import clear_l2_cache


def timed(function, repeats=9):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def family(n, block, local_n, local_solver):
    batch = 40
    pairs = n // (2 * block)
    local_batch = batch * pairs
    torch.manual_seed(1650 + n)
    local = torch.randn((local_batch, local_n, local_n), device="cuda")
    local = 0.5 * (local + local.mT)

    left = torch.randn((local_batch, n, 2 * block), device="cuda")
    rotation = torch.randn((local_batch, 2 * block, 2 * block), device="cuda")

    def three_block_applies():
        first = left @ rotation
        second = left @ rotation
        third = left @ rotation
        return first, second, third

    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        apply_high = timed(three_block_applies)
        torch.set_float32_matmul_precision("highest")
        apply_highest = timed(three_block_applies)
    finally:
        torch.set_float32_matmul_precision(previous)

    local_timing = timed(lambda: local_solver(local))
    return {
        "n": n,
        "block": block,
        "pairs_per_round": pairs,
        "dependent_rounds": 9,
        "local_shape": list(local.shape),
        "local_evd": local_timing,
        "three_block_applies_high": apply_high,
        "three_block_applies_highest": apply_highest,
        "nine_round_projection_high_ms": 9.0
        * (local_timing["median_ms"] + apply_high["median_ms"]),
        "nine_round_projection_highest_ms": 9.0
        * (local_timing["median_ms"] + apply_highest["median_ms"]),
    }


def main():
    report = {
        "experiment": "E1650 small block-Jacobi component floors",
        "n176_b44": family(176, 44, 96, sub._e204_rankdef_n96_eigh),
        "n352_b88": family(352, 88, 176, sub._e202_n352_child176_eigh),
        "budgets_ms": {"n176": 0.50, "n352": 1.80},
        "exclusions": [
            "pair gather and scatter",
            "two-sided matrix layout transitions",
            "round-robin schedule and synchronization",
            "final sorting and output stores",
        ],
    }
    path = ROOT / "results/e1650_small_block_jacobi_floor.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
