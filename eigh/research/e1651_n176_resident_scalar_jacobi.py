"""E1651: force the existing resident scalar-Jacobi core on dense n176."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@lru_cache(maxsize=None)
def kernel(sweeps: int):
    name = f"e1651_n176_dense_resident_scalar_jacobi_s{sweeps}"
    source = sub._E1630_N176_JACOBI_SOURCE
    source = source.replace(sub._E1630_N176_JACOBI_NAME, name, 1)
    source = source.replace("constexpr int SWEEPS = 8;", f"constexpr int SWEEPS = {sweeps};", 1)
    source = source.replace("if (!unsafe) {", "if (false) {", 1)
    old = """    float value = 0.0f;
    if (row == column) value = diagonal[value_base + row];
    else if (row + 1 == column) value = off[value_base + row];
    else if (column + 1 == row) value = off[value_base + column];
    a[index] = value;"""
    new = """    const float value = diagonal[vector_base + index];
    a[index] = value;"""
    if source.count(old) != 1:
        raise RuntimeError("dense initialization anchor changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def solve(data, sweeps):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.zeros((batch, 176), device="cuda")
    workspace = torch.empty_like(data)
    dummy = torch.empty_like(values)
    scales = torch.ones((batch,), device="cuda")
    kernel(sweeps).launch(
        (batch, 1, 1),
        (256, 1, 1),
        (data, dummy, vectors, values, workspace, scales, batch),
        shared_mem=176 * 176 * 4,
    )
    return vectors, values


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
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    data = generate_input(
        40, 176, 1, benchmark_input_seed(423011), "dense"
    )
    tests = {}
    for sweeps in (4, 6, 8, 10):
        output = solve(data, sweeps)
        tests[str(sweeps)] = {
            "checker": list(check_implementation(data, output)),
            "timing": timed(lambda s=sweeps: solve(data, s)),
        }
    report = {
        "experiment": "E1651 direct resident scalar Jacobi n176",
        "shape": list(data.shape),
        "baseline_ms": 0.6243,
        "target_ms": 0.50,
        "tests": tests,
    }
    path = ROOT / "results/e1651_n176_resident_scalar_jacobi.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
