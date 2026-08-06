"""E1503: direct parent A/B for the E1502 768-thread n176 solve."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1502_n176_solve_thread_sweep import KERNELS
from utils import clear_l2_cache


EXPECTED = "7f66a70980ffe2e9b3f1a4206ef12332a6d4f4634e4e49acf803babd9608a400"
OUTPUT = ROOT / "results/e1503_n176_solve768_parent.json"


@torch.no_grad()
def candidate(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data); values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data); diagonal = torch.empty_like(values); off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    sub._e185_reduce176_block4_kernel().launch(
        (batch, 1, 1), (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    KERNELS[768].launch(
        (batch * 2, 1, 1), (768, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    safe = torch.empty((), device=data.device, dtype=torch.bool)
    sub._e185_n176_output_guard_kernel().launch(
        (1, 1, 1), (32, 1, 1), (values, safe, batch)
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    if bool(safe.item()): return vectors, values
    return sub._direct_n176_guarded_eigh(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=60):
    functions = {"base": lambda: sub.custom_kernel(data), "solve768": lambda: candidate(data)}
    for function in functions.values():
        for _ in range(5): function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}; savings = []
    names = tuple(functions)
    for repeat in range(pairs):
        order = names if not repeat & 1 else tuple(reversed(names))
        row = {name: elapsed(functions[name]) for name in order}
        for name in names: samples[name].append(row[name])
        savings.append(row["base"] - row["solve768"])
    return {
        "medians_ms": {name: statistics.median(values) for name, values in samples.items()},
        "paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings), "pairs": pairs,
        "samples_ms": samples, "savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED: raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    output = candidate(data)
    result = {
        "experiment": "E1503 n176 solve768 parent",
        "submission_sha256": digest,
        "checker": list(check_implementation(data, output)),
        "parent": paired(data),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
