"""E1490: current E1383 n176 parent, phase, and CUDA-kernel profile."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
from torch.profiler import ProfilerActivity, profile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "60029b20fd297b98d128eb3807a8ed47a74532200d25f10da413a10a9c925cbc"
OUTPUT = ROOT / "results/e1490_n176_current_profile.json"


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def timing(function, repeats=40):
    for _ in range(4):
        function()
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def allocate(batch, device):
    vectors = torch.empty((batch, 176, 176), device=device)
    values = torch.empty((batch, 176), device=device)
    saved = torch.empty_like(vectors)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=device, dtype=torch.int64)
    return vectors, values, saved, diagonal, off, timers


@torch.no_grad()
def reduce_stage(data, work):
    _, _, saved, diagonal, off, timers = work
    sub._e185_reduce176_block4_kernel().launch(
        (data.shape[0], 1, 1),
        (768, 1, 1),
        (data, saved, diagonal, off, timers),
        shared_mem=sub._E185_N176_BLOCK4_SHARED_BYTES,
    )
    return saved


@torch.no_grad()
def solve_stage(work):
    vectors, values, saved, diagonal, off, timers = work
    sub._e148_solve176_kernel(23, parallel_mgs=True).launch(
        (vectors.shape[0] * 2, 1, 1),
        (256, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        shared_mem=sub._E148_SOLVE176_SHARED_BYTES,
    )
    return vectors, values


@torch.no_grad()
def replay_stage(work):
    vectors, _, saved, _, _, _ = work
    return sub._tensor_wy_backtransform_saved_(vectors, saved)


@torch.no_grad()
def guard_stage(work, output):
    _, values, _, _, _, _ = work
    sub._e185_n176_output_guard_kernel().launch(
        (1, 1, 1), (32, 1, 1), (values, output, values.shape[0])
    )
    return output


@torch.no_grad()
def cuda_kernels(data):
    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    aggregate = defaultdict(lambda: [0, 0.0])
    ordered = []
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        milliseconds = float(event.device_time_total) / 1000.0
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += milliseconds
        ordered.append({"name": event.name, "milliseconds": milliseconds})
    rows = [
        {"name": name, "count": value[0], "milliseconds": value[1]}
        for name, value in aggregate.items()
    ]
    rows.sort(key=lambda row: row["milliseconds"], reverse=True)
    return output, rows, ordered


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 176, 1, benchmark_input_seed(423011), "dense")
    work = allocate(40, data.device)
    safe = torch.empty((), device=data.device, dtype=torch.bool)
    reduce_stage(data, work)
    solve_stage(work)
    torch.cuda.synchronize()
    warm = sub.custom_kernel(data)
    torch.cuda.synchronize()

    timings = {
        "custom_kernel": timing(lambda: sub.custom_kernel(data)),
        "fast_parent_without_host_guard_branch": timing(
            lambda: sub._e185_fast_n176_eigh(data, output_guard=safe)
        ),
        "reduce": timing(lambda: reduce_stage(data, work)),
        "solve": timing(lambda: solve_stage(work)),
        "replay_in_place": timing(lambda: replay_stage(work)),
        "output_guard": timing(lambda: guard_stage(work, safe)),
    }
    profiled, kernels, ordered = cuda_kernels(data)
    result = {
        "experiment": "E1490 current E1383 n176 profile",
        "submission_sha256": digest,
        "warm_checker": list(check_implementation(data, warm)),
        "profile_checker": list(check_implementation(data, profiled)),
        "timings": timings,
        "top_cuda_kernels": kernels,
        "ordered_cuda_kernels": ordered,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
