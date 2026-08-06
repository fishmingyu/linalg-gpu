"""E992a: stable counting order + Triton gather for mixed512's frontend.

The candidate replaces ``route_ids -> torch.sort -> index_select`` with:

1. one nine-program stable counting-order kernel; and
2. one tuned contiguous gather kernel.

Each category program independently classifies the 640 rows, computes its
stable local prefix with ``tl.cumsum``, and writes a disjoint order segment.
This deliberately preserves the baseline order within every route.  The
submission source is imported read-only and never modified.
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
EXPECTED_SHA = "74d6b9f36e8e5399b4eb4442db3d45e0da7de20e0b8377a1a6419d63a21caab7"
OUTPUT = ROOT / "results/e992a_mixed512_frontend_fusion_b1024_74d6b9f3.json"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


if digest(SOURCE) != EXPECTED_SHA:
    raise RuntimeError(f"submission source moved: {digest(SOURCE)}")

spec = importlib.util.spec_from_file_location("e992a_submission", SOURCE)
if spec is None or spec.loader is None:
    raise RuntimeError("cannot import submission")
sub = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sub)

sys.path.insert(0, str(ROOT))
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


@triton.jit
def _e992a_route_from_stats(stats, index, mask):
    trace = tl.load(stats + index * 5, mask=mask, other=0.0)
    frobenius2 = tl.maximum(
        tl.load(stats + index * 5 + 1, mask=mask, other=1.0),
        1.0e-30,
    )
    row_min = tl.maximum(
        tl.load(stats + index * 5 + 2, mask=mask, other=1.0),
        1.0e-30,
    )
    row_max = tl.load(stats + index * 5 + 3, mask=mask, other=1.0)
    dynamic = row_max / row_min
    positive = trace / tl.sqrt(frobenius2)

    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6)
    rowscale = dynamic >= 1.0e6
    repeated = (dynamic < 1.8) & (tl.abs(positive) < 1.0e-4)
    clustered = (dynamic < 1.01) & (positive > 1.0)
    lowrank = (
        (dynamic >= 1.8) & (dynamic < 3.1) & (positive > 11.0)
    )
    psd = (
        (dynamic >= 2.5)
        & (dynamic < 8.0)
        & (positive > 8.0)
        & (positive < 11.0)
    )
    spectrum = (
        (dynamic < 3.0)
        & (tl.abs(positive) < 0.2)
        & ~repeated
    )
    band = (
        (dynamic >= 3.0)
        & (dynamic < 100.0)
        & (tl.abs(positive) < 1.0)
    )
    route = tl.full(index.shape, 1, tl.int32)
    route = tl.where(band, 3, route)
    route = tl.where(spectrum, 2, route)
    route = tl.where(psd, 7, route)
    route = tl.where(lowrank, 0, route)
    route = tl.where(clustered, 6, route)
    route = tl.where(repeated, 5, route)
    route = tl.where(rowscale, 8, route)
    route = tl.where(dense, 4, route)
    return route


@triton.jit
def _e992a_stable_counting_order_kernel(
    stats,
    order,
    counts,
    batch: tl.constexpr,
    BLOCK: tl.constexpr,
):
    category = tl.program_id(0)
    index = tl.arange(0, BLOCK)
    mask = index < batch
    route = _e992a_route_from_stats(stats, index, mask)
    selected = mask & (route == category)
    prefix = tl.cumsum(selected.to(tl.int32), axis=0) - 1
    start = tl.sum(
        tl.where(mask & (route < category), 1, 0), axis=0
    )
    amount = tl.sum(tl.where(selected, 1, 0), axis=0)
    tl.store(order + start + prefix, index, mask=selected)
    tl.store(counts + category, amount)


@triton.jit
def _e992a_route_gather_kernel(
    data,
    order,
    packed,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    packed_matrix = tl.program_id(0)
    chunk = tl.program_id(1)
    source_matrix = tl.load(order + packed_matrix).to(tl.int64)
    linear = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = linear < ELEMENTS
    value = tl.load(
        data + source_matrix * ELEMENTS + linear,
        mask=mask,
    )
    tl.store(
        packed + packed_matrix * ELEMENTS + linear,
        value,
        mask=mask,
    )


@torch.no_grad()
def _e992a_stable_order(
    stats: torch.Tensor,
    batch: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.empty((batch,), device=stats.device, dtype=torch.int32)
    counts = torch.empty((9,), device=stats.device, dtype=torch.int32)
    _e992a_stable_counting_order_kernel[(9,)](
        stats,
        order,
        counts,
        batch=batch,
        BLOCK=triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    return order, counts


@torch.no_grad()
def _e992a_gather(
    data: torch.Tensor,
    order: torch.Tensor,
    *,
    block: int = 1024,
) -> torch.Tensor:
    packed = torch.empty_like(data)
    elements = data.shape[1] * data.shape[2]
    _e992a_route_gather_kernel[
        (data.shape[0], triton.cdiv(elements, block))
    ](
        data,
        order,
        packed,
        ELEMENTS=elements,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return packed


@torch.no_grad()
def _e992a_frontend(
    data: torch.Tensor,
    stats: torch.Tensor,
    *,
    block: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    order, counts = _e992a_stable_order(stats, data.shape[0])
    packed = _e992a_gather(data, order, block=block)
    return packed, order, counts


sub._e992a_frontend = _e992a_frontend


def build_candidate():
    source = inspect.getsource(sub._mixed512_eigh_scheduled)
    old = '''    route_ids = torch.empty(
        (batch,), device=data.device, dtype=torch.int32
    )
    counts_device = torch.zeros(
        (9,), device=data.device, dtype=torch.int32
    )
    _e185_mixed512_route_ids_kernel[(1,)](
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
'''
    new = '''    packed, order, counts_device = _e992a_frontend(
        data, stats, block=1024
    )
'''
    if source.count(old) != 1:
        raise RuntimeError("scheduler frontend anchor changed")
    source = source.replace(
        "def _mixed512_eigh_scheduled(",
        "def _e992a_mixed512_eigh_scheduled(",
        1,
    ).replace(old, new, 1)
    exec(source, sub.__dict__)
    return sub._e992a_mixed512_eigh_scheduled


candidate_scheduler = build_candidate()
baseline_scheduler = sub._mixed512_eigh_scheduled


def measure(function, repeats: int = 20) -> dict:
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
        calls = ((baseline, baseline_samples), (candidate, candidate_samples))
        if pair % 2:
            calls = tuple(reversed(calls))
        for function, samples in calls:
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


@torch.no_grad()
def baseline_frontend(data, stats, *, sync_counts=False):
    batch = data.shape[0]
    route_ids = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts,
        batch=batch,
        BLOCK=triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    packed = data.index_select(0, order)
    if sync_counts:
        counts.cpu().tolist()
    return packed, order, counts, route_ids


@torch.no_grad()
def candidate_frontend(data, stats, *, block=1024, sync_counts=False):
    packed, order, counts = _e992a_frontend(data, stats, block=block)
    if sync_counts:
        counts.cpu().tolist()
    return packed, order, counts


def call_custom_with_scheduler(data, scheduler):
    old = sub._mixed512_eigh_scheduled
    sub._mixed512_eigh_scheduled = scheduler
    try:
        return sub.custom_kernel(data)
    finally:
        sub._mixed512_eigh_scheduled = old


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
    actual_seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, actual_seed, "mixed")
    route_flags, stats = sub._e154_fused_n512_route(data)
    if not (route_flags & 2):
        raise RuntimeError(f"unexpected route flags {route_flags}")

    baseline_once = baseline_frontend(data, stats)
    candidate_once = candidate_frontend(data, stats)
    frontend_bitwise = {
        "order": bool(torch.equal(baseline_once[1], candidate_once[1])),
        "counts": bool(torch.equal(baseline_once[2], candidate_once[2])),
        "packed": bool(torch.equal(baseline_once[0], candidate_once[0])),
    }
    if not all(frontend_bitwise.values()):
        raise RuntimeError(f"frontend mismatch: {frontend_bitwise}")

    route_ids = baseline_once[3]
    baseline_order = baseline_once[1]
    route_only = measure(
        lambda: _baseline_route_only(stats, data.shape[0]), repeats=24
    )
    sort_only = measure(lambda: torch.sort(route_ids), repeats=24)
    index_select_only = measure(
        lambda: data.index_select(0, baseline_order), repeats=20
    )
    stable_order_only = measure(
        lambda: _e992a_stable_order(stats, data.shape[0]), repeats=24
    )
    gather_blocks = {
        str(block): measure(
            lambda block=block: _e992a_gather(data, baseline_order, block=block),
            repeats=16,
        )
        for block in (1024, 2048, 4096, 8192)
    }
    frontend = {
        "baseline": measure(lambda: baseline_frontend(data, stats), repeats=20),
        "candidate": measure(
            lambda: candidate_frontend(data, stats), repeats=20
        ),
        "baseline_with_counts_sync": measure(
            lambda: baseline_frontend(data, stats, sync_counts=True), repeats=16
        ),
        "candidate_with_counts_sync": measure(
            lambda: candidate_frontend(data, stats, sync_counts=True), repeats=16
        ),
    }

    baseline_output = baseline_scheduler(data, stats)
    candidate_output = candidate_scheduler(data, stats)
    torch.cuda.synchronize()
    scheduler_bitwise = bool(
        torch.equal(baseline_output[0], candidate_output[0])
        and torch.equal(baseline_output[1], candidate_output[1])
    )
    scheduler_checker = check_implementation(data, candidate_output)
    del baseline_output, candidate_output

    scheduler_parent = paired_measure(
        lambda: baseline_scheduler(data, stats),
        lambda: candidate_scheduler(data, stats),
        pairs=24,
    )
    custom_checker = check_implementation(
        data, call_custom_with_scheduler(data, candidate_scheduler)
    )
    custom_parent = paired_measure(
        lambda: call_custom_with_scheduler(data, baseline_scheduler),
        lambda: call_custom_with_scheduler(data, candidate_scheduler),
        pairs=24,
    )

    result = {
        "experiment": "E992a mixed512 stable counting-order + fused gather",
        "source_sha256": EXPECTED_SHA,
        "source_unchanged": digest(SOURCE) == EXPECTED_SHA,
        "environment": environment(),
        "actual_seed": actual_seed,
        "counts": baseline_once[2].cpu().tolist(),
        "frontend_bitwise": frontend_bitwise,
        "correctness": {
            "scheduler_bitwise": scheduler_bitwise,
            "scheduler_checker": list(scheduler_checker),
            "custom_checker": list(custom_checker),
        },
        "phase": {
            "route_only": route_only,
            "sort_only": sort_only,
            "index_select_only": index_select_only,
            "stable_order_only": stable_order_only,
            "gather_blocks": gather_blocks,
            "frontend": frontend,
        },
        "scheduler_parent": scheduler_parent,
        "custom_kernel_parent": custom_parent,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


@torch.no_grad()
def _baseline_route_only(stats, batch):
    route_ids = torch.empty((batch,), device=stats.device, dtype=torch.int32)
    counts = torch.zeros((9,), device=stats.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts,
        batch=batch,
        BLOCK=triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    return route_ids, counts


if __name__ == "__main__":
    main()
