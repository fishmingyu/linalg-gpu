"""Measure the upper bound from pooling mixed512's two n256 leaf waves.

This is intentionally research-only.  It captures the two production leaf
inputs, then compares two ordinary default-queue calls with one concatenated
call.  The experiment does not defer or reorder any production work.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]


def elapsed(call):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def paired(sequential, pooled, pairs=24):
    for call in (sequential, pooled, pooled, sequential):
        output = call()
        del output
    torch.cuda.synchronize()
    samples = {"sequential": [], "pooled": []}
    deltas = []
    for pair in range(pairs):
        order = ("sequential", "pooled") if pair % 2 == 0 else (
            "pooled", "sequential"
        )
        local = {}
        for label in order:
            duration, output = elapsed(
                sequential if label == "sequential" else pooled
            )
            samples[label].append(duration)
            local[label] = duration
            del output
        deltas.append(local["pooled"] - local["sequential"])
    sequential_ms = statistics.median(samples["sequential"])
    pooled_ms = statistics.median(samples["pooled"])
    return {
        "pairs": pairs,
        "sequential_median_ms": sequential_ms,
        "pooled_median_ms": pooled_ms,
        "speedup": sequential_ms / pooled_ms,
        "saving_ms": sequential_ms - pooled_ms,
        "paired_median_delta_ms": statistics.median(deltas),
        "pooled_faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, seed, "mixed")
    sub.custom_kernel(data)
    torch.cuda.synchronize()

    captured = []
    original = sub._e208_dense1024_leaf_eigh

    def capture(matrix):
        captured.append(matrix.detach().clone())
        return original(matrix)

    sub._e208_dense1024_leaf_eigh = capture
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e208_dense1024_leaf_eigh = original

    if len(captured) != 2:
        raise RuntimeError(f"expected two leaf waves, captured {len(captured)}")
    pooled_input = torch.cat(captured, dim=0)

    def sequential():
        return tuple(original(matrix) for matrix in captured)

    def pooled():
        return original(pooled_input)

    sequential_output = sequential()
    pooled_output = pooled()
    split = captured[0].shape[0]
    pooled_parts = tuple(
        (tensor[:split], tensor[split:]) for tensor in pooled_output
    )
    max_abs = []
    for output_index in range(2):
        for wave in range(2):
            max_abs.append(
                (sequential_output[wave][output_index] - pooled_parts[output_index][wave])
                .abs()
                .amax()
                .item()
            )

    result = {
        "device": torch.cuda.get_device_name(),
        "seed": seed,
        "leaf_shapes": [list(matrix.shape) for matrix in captured],
        "pooled_shape": list(pooled_input.shape),
        "max_abs_differences": max_abs,
        "bit_exact": max(max_abs) == 0.0,
        "timing": paired(sequential, pooled),
        "production_modified": False,
    }
    path = ROOT / "results" / "e475_mixed512_leaf_pool_economics.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
