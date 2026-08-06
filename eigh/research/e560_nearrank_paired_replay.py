"""E560: replay nearrank1024's compact-WY factors as two T192 nodes."""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ORIGINAL_COMPACT = sub.compact_wy_orthogonalize_1024x384


def paired_compact(module, matrix, **kwargs):
    return ORIGINAL_COMPACT(module, matrix, paired_replay=True, **kwargs)


@torch.no_grad()
def candidate(data):
    original = sub.compact_wy_orthogonalize_1024x384
    sub.compact_wy_orthogonalize_1024x384 = paired_compact
    try:
        return sub.custom_kernel(data)
    finally:
        sub.compact_wy_orthogonalize_1024x384 = original


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 0, benchmark_input_seed(770005), "nearrank")
    functions = {"base": lambda: sub.custom_kernel(data), "paired": lambda: candidate(data)}
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    outputs = {}
    for repeat in range(16):
        order = ("base", "paired") if repeat % 2 == 0 else ("paired", "base")
        for name in order:
            clear_l2_cache()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            outputs[name] = functions[name]()
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end))
    for name in functions:
        print(
            name,
            "median", statistics.median(samples[name]),
            "samples", samples[name],
            "check", check_implementation(data, outputs[name]),
        )


if __name__ == "__main__":
    main()
