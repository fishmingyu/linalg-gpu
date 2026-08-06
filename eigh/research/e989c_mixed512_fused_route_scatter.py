"""E989c: source-locked mixed512 fused route-output scatter.

The current scheduler solves nine contiguous route slices and then scatters
each vector/value pair with eighteen separate advanced-index assignments.
This harness replaces only that terminal data movement with one Triton grid.
It never edits production ``submission.py``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "submission.py"
EXPECTED_SHA = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e989c_mixed512_fused_route_scatter_bad6f6e3.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if digest(SOURCE) != EXPECTED_SHA:
    raise RuntimeError(f"submission source moved: {digest(SOURCE)}")

spec = importlib.util.spec_from_file_location("e989c_submission", SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import submission")
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

sys.path.insert(0, str(ROOT))
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@triton.jit
def _e989c_fused_route_scatter_kernel(
    v0, v1, v2, v3, v4, v5, v6, v7, v8,
    l0, l1, l2, l3, l4, l5, l6, l7, l8,
    order, counts, output_v, output_l,
    N: tl.constexpr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    packed_matrix = tl.program_id(0)
    chunk = tl.program_id(1)
    c0 = tl.load(counts + 0)
    c1 = tl.load(counts + 1)
    c2 = tl.load(counts + 2)
    c3 = tl.load(counts + 3)
    c4 = tl.load(counts + 4)
    c5 = tl.load(counts + 5)
    c6 = tl.load(counts + 6)
    c7 = tl.load(counts + 7)
    s1 = c0
    s2 = s1 + c1
    s3 = s2 + c2
    s4 = s3 + c3
    s5 = s4 + c4
    s6 = s5 + c5
    s7 = s6 + c6
    s8 = s7 + c7
    route = (
        (packed_matrix >= s1).to(tl.int32)
        + (packed_matrix >= s2).to(tl.int32)
        + (packed_matrix >= s3).to(tl.int32)
        + (packed_matrix >= s4).to(tl.int32)
        + (packed_matrix >= s5).to(tl.int32)
        + (packed_matrix >= s6).to(tl.int32)
        + (packed_matrix >= s7).to(tl.int32)
        + (packed_matrix >= s8).to(tl.int32)
    )
    start = tl.where(
        route == 0,
        0,
        tl.where(
            route == 1,
            s1,
            tl.where(
                route == 2,
                s2,
                tl.where(
                    route == 3,
                    s3,
                    tl.where(
                        route == 4,
                        s4,
                        tl.where(
                            route == 5,
                            s5,
                            tl.where(
                                route == 6,
                                s6,
                                tl.where(route == 7, s7, s8),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )
    local_matrix = packed_matrix - start
    destination = tl.load(order + packed_matrix).to(tl.int64)
    linear = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = linear < ELEMENTS
    source = local_matrix * ELEMENTS + linear
    value = tl.load(v0 + source, mask=valid & (route == 0), other=0.0)
    value += tl.load(v1 + source, mask=valid & (route == 1), other=0.0)
    value += tl.load(v2 + source, mask=valid & (route == 2), other=0.0)
    value += tl.load(v3 + source, mask=valid & (route == 3), other=0.0)
    value += tl.load(v4 + source, mask=valid & (route == 4), other=0.0)
    value += tl.load(v5 + source, mask=valid & (route == 5), other=0.0)
    value += tl.load(v6 + source, mask=valid & (route == 6), other=0.0)
    value += tl.load(v7 + source, mask=valid & (route == 7), other=0.0)
    value += tl.load(v8 + source, mask=valid & (route == 8), other=0.0)
    tl.store(output_v + destination * ELEMENTS + linear, value, mask=valid)

    value_mask = (chunk == 0) & (linear < N)
    value_source = local_matrix * N + linear
    eigen = tl.load(l0 + value_source, mask=value_mask & (route == 0), other=0.0)
    eigen += tl.load(l1 + value_source, mask=value_mask & (route == 1), other=0.0)
    eigen += tl.load(l2 + value_source, mask=value_mask & (route == 2), other=0.0)
    eigen += tl.load(l3 + value_source, mask=value_mask & (route == 3), other=0.0)
    eigen += tl.load(l4 + value_source, mask=value_mask & (route == 4), other=0.0)
    eigen += tl.load(l5 + value_source, mask=value_mask & (route == 5), other=0.0)
    eigen += tl.load(l6 + value_source, mask=value_mask & (route == 6), other=0.0)
    eigen += tl.load(l7 + value_source, mask=value_mask & (route == 7), other=0.0)
    eigen += tl.load(l8 + value_source, mask=value_mask & (route == 8), other=0.0)
    tl.store(output_l + destination * N + linear, eigen, mask=value_mask)


@torch.no_grad()
def _e989c_fused_route_scatter(
    outputs: tuple,
    order: torch.Tensor,
    counts: torch.Tensor,
    *,
    block: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = order.shape[0]
    n = outputs[0][0].shape[-1]
    vectors = torch.empty((batch, n, n), device=order.device)
    values = torch.empty((batch, n), device=order.device)
    group_vectors = tuple(output[0] for output in outputs)
    group_values = tuple(output[1] for output in outputs)
    _e989c_fused_route_scatter_kernel[
        (batch, triton.cdiv(n * n, block))
    ](
        *group_vectors,
        *group_values,
        order,
        counts,
        vectors,
        values,
        N=n,
        ELEMENTS=n * n,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return vectors, values


sub._e989c_fused_route_scatter = _e989c_fused_route_scatter


def build_candidate():
    source = inspect.getsource(sub._mixed512_eigh_scheduled)
    old = '''    vectors = torch.empty_like(data)
    values = torch.empty(
        (batch, n), device=data.device, dtype=data.dtype
    )
    routed_outputs = (
        (0, starts[1], lowrank_output),
        (starts[1], starts[2], dense_exact_output),
        (starts[2], starts[3], spectrum_output),
        (starts[3], starts[4], band_output),
        (starts[4], starts[5], dense_output),
        (starts[5], starts[6], repeated_output),
        (starts[6], starts[7], clustered_output),
        (starts[7], starts[8], psd_output),
        (starts[8], starts[9], rowscale_output),
    )
    for begin, end, output in routed_outputs:
        destination = order[begin:end]
        vectors[destination] = output[0]
        values[destination] = output[1]
    return vectors, values
'''
    new = '''    outputs = (
        lowrank_output,
        dense_exact_output,
        spectrum_output,
        band_output,
        dense_output,
        repeated_output,
        clustered_output,
        psd_output,
        rowscale_output,
    )
    return _e989c_fused_route_scatter(
        outputs, order, counts_device, block=4096
    )
'''
    if source.count(old) != 1:
        raise RuntimeError("scheduler scatter anchor changed")
    source = source.replace(
        "def _mixed512_eigh_scheduled(",
        "def _e989c_mixed512_eigh_scheduled(",
        1,
    ).replace(old, new, 1)
    exec(source, sub.__dict__)
    return sub._e989c_mixed512_eigh_scheduled


candidate_scheduler = build_candidate()
baseline_scheduler = sub._mixed512_eigh_scheduled


def measure(function, repeats: int = 16) -> dict:
    for _ in range(3):
        result = function()
        del result
    torch.cuda.synchronize()
    gpu_samples = []
    wall_samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall_begin = time.perf_counter()
        begin.record()
        result = function()
        end.record()
        end.synchronize()
        gpu_samples.append(float(begin.elapsed_time(end)))
        wall_samples.append((time.perf_counter() - wall_begin) * 1e3)
        del result
    return {
        "gpu_median_ms": statistics.median(gpu_samples),
        "gpu_samples_ms": gpu_samples,
        "wall_median_ms": statistics.median(wall_samples),
        "wall_samples_ms": wall_samples,
    }


def paired_measure(baseline, candidate, pairs: int = 24) -> dict:
    for _ in range(2):
        baseline_result = baseline()
        candidate_result = candidate()
        del baseline_result, candidate_result
    torch.cuda.synchronize()
    baseline_samples = []
    candidate_samples = []
    for pair in range(pairs):
        order = ((baseline, baseline_samples), (candidate, candidate_samples))
        if pair % 2:
            order = tuple(reversed(order))
        for function, samples in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            result = function()
            end.record()
            end.synchronize()
            samples.append(float(begin.elapsed_time(end)))
            del result
    savings = [a - b for a, b in zip(baseline_samples, candidate_samples)]
    return {
        "baseline_median_ms": statistics.median(baseline_samples),
        "candidate_median_ms": statistics.median(candidate_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": baseline_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_savings_ms": savings,
    }


def environment() -> dict:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    return {
        "hostname": os.uname().nodename,
        "device": props.name,
        "uuid": str(props.uuid),
        "sm_count": props.multi_processor_count,
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "processes": processes.splitlines(),
    }


@torch.no_grad()
def main():
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    route_flags, stats = sub._e154_fused_n512_route(data)
    if not (route_flags & 2):
        raise RuntimeError(f"unexpected route flags {route_flags}")

    # Construct representative route buffers and isolate the terminal copy.
    batch, n, _ = data.shape
    route_ids = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts_device = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts_device,
        batch=batch,
        BLOCK=triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    packed = data.index_select(0, order)
    counts = [int(value) for value in counts_device.cpu().tolist()]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    packed_values = packed.diagonal(dim1=-2, dim2=-1).clone()
    outputs = tuple(
        (
            packed[starts[i] : starts[i + 1]].clone(),
            packed_values[starts[i] : starts[i + 1]].clone(),
        )
        for i in range(9)
    )

    def baseline_scatter():
        vectors = torch.empty_like(data)
        values = torch.empty((batch, n), device=data.device)
        for i, output in enumerate(outputs):
            destination = order[starts[i] : starts[i + 1]]
            vectors[destination] = output[0]
            values[destination] = output[1]
        return vectors, values

    base_once = baseline_scatter()
    block_timings = {}
    candidate_once = None
    for block in (1024, 2048, 4096, 8192, 16384):
        function = lambda block=block: _e989c_fused_route_scatter(
            outputs, order, counts_device, block=block
        )
        output = function()
        if not (
            torch.equal(base_once[0], output[0])
            and torch.equal(base_once[1], output[1])
        ):
            raise RuntimeError(f"scatter mismatch at block {block}")
        block_timings[str(block)] = measure(function, repeats=12)
        if block == 4096:
            candidate_once = output
        else:
            del output
    del candidate_once, base_once
    baseline_scatter_timing = measure(baseline_scatter, repeats=12)

    baseline_output = baseline_scheduler(data, stats)
    candidate_output = candidate_scheduler(data, stats)
    torch.cuda.synchronize()
    bitwise = bool(
        torch.equal(baseline_output[0], candidate_output[0])
        and torch.equal(baseline_output[1], candidate_output[1])
    )
    checker = check_implementation(data, candidate_output)
    del baseline_output, candidate_output

    parent = paired_measure(
        lambda: baseline_scheduler(data, stats),
        lambda: candidate_scheduler(data, stats),
        pairs=24,
    )

    original = sub._mixed512_eigh_scheduled
    sub._mixed512_eigh_scheduled = candidate_scheduler
    try:
        custom_checker = check_implementation(data, sub.custom_kernel(data))
        custom_candidate = paired_measure(
            lambda: _call_custom_with_scheduler(data, original),
            lambda: _call_custom_with_scheduler(data, candidate_scheduler),
            pairs=16,
        )
    finally:
        sub._mixed512_eigh_scheduled = original

    result = {
        "experiment": "E989c current mixed512 fused route scatter",
        "source_sha256": EXPECTED_SHA,
        "source_unchanged": digest(SOURCE) == EXPECTED_SHA,
        "environment": environment(),
        "counts": counts,
        "correctness": {
            "scheduler_bitwise": bitwise,
            "scheduler_checker": list(checker),
            "custom_checker": list(custom_checker),
        },
        "stage": {
            "baseline": baseline_scatter_timing,
            "blocks": block_timings,
        },
        "scheduler_parent": parent,
        "custom_kernel_parent": custom_candidate,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def _call_custom_with_scheduler(data, scheduler):
    old = sub._mixed512_eigh_scheduled
    sub._mixed512_eigh_scheduled = scheduler
    try:
        return sub.custom_kernel(data)
    finally:
        sub._mixed512_eigh_scheduled = old


if __name__ == "__main__":
    main()
