"""E1159: two-CTA owner/update cluster for the batch-40 n176 reducer."""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e224_n176_cluster4 import _owner_cluster4_source
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "b50d73f36eee4c8a129578a09156caf336f2a1d4f70583838f6f8c2b4599e698"
NAME = "e1159_reduce176_owner_cluster2"
ORIGINAL = sub._e185_fast_n176_eigh


def source():
    text = _owner_cluster4_source()
    replacements = (
        ("research_e224_reduce176_owner_cluster4", NAME),
        ("__cluster_dims__(4,1,1)", "__cluster_dims__(2,1,1)"),
        ("mid=blockIdx.x>>2", "mid=blockIdx.x>>1"),
        ("constexpr int PAIRS=16,ROWS=192;", "constexpr int PAIRS=16,ROWS=96;"),
    )
    for old, new in replacements:
        if text.count(old) != 1:
            raise RuntimeError(f"cluster2 source anchor changed: {old}")
        text = text.replace(old, new, 1)
    return text


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def candidate(data, *, output_guard=None):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=data.device, dtype=torch.int64)
    kernel().launch(
        (batch * 2, 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (batch * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    if output_guard is not None:
        sub._e185_n176_output_guard_kernel().launch(
            (1, 1, 1), (32, 1, 1), (values, output_guard, batch)
        )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(enabled):
    sub._e185_fast_n176_eigh = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e185_fast_n176_eigh = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, repeats=32):
    functions = {
        False: lambda: parent(data, False),
        True: lambda: parent(data, True),
    }
    for enabled in (False, True, True, False):
        functions[enabled]()
    torch.cuda.synchronize()
    samples = {False: [], True: []}
    savings = []
    for index in range(repeats):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = elapsed(functions[enabled])
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": repeats,
        "base_samples_ms": samples[False],
        "candidate_samples_ms": samples[True],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        40, 176, 1, benchmark_input_seed(423011), "dense"
    )
    base = parent(data, False)
    trial = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "experiment": "E1159 n176 owner cluster2",
        "submission_sha256": digest,
        "base_checker": list(check_implementation(data, base)),
        "candidate_checker": list(check_implementation(data, trial)),
        "q_max_abs": float((base[0] - trial[0]).abs().amax()),
        "l_max_abs": float((base[1] - trial[1]).abs().amax()),
        "timing": paired(data),
    }
    output = ROOT / "results/e1159_n176_owner_cluster2.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
