"""E817: source-locked mixed512 route/control dataflow screen.

This is an independent harness.  It imports the archived E813 candidate and
does not modify production submission.py.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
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
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e817_mixed512_route_dataflow_504cd8ce.json"
LOG = ROOT / "results/e817_mixed512_route_dataflow_504cd8ce.log"


def load_submission():
    spec = importlib.util.spec_from_file_location("e817_submission", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sub = load_submission()
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(stage: str):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != GPU_UUID:
        raise RuntimeError(f"wrong GPU {uuid}")
    if current != default:
        raise RuntimeError("default stream required")
    process_text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in process_text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign process on GPU2 at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
        "archive_hash": digest(SOURCE),
        "active_hash": digest(ROOT / "submission.py"),
    }


@triton.jit
def _device_route_order_kernel(route_ids, counts, cursors, order, batch: tl.constexpr):
    matrix = tl.program_id(0)
    route = tl.load(route_ids + matrix)
    offset = 0
    for candidate in tl.static_range(0, 9):
        count = tl.load(counts + candidate)
        offset += tl.where(route > candidate, count, 0)
    local = tl.atomic_add(cursors + route, 1)
    tl.store(order + offset + local, matrix)


@triton.jit
def _fused_scatter_vectors_values_kernel(
    v0, v1, v2, v3, v4, v5, v6, v7, v8,
    l0, l1, l2, l3, l4, l5, l6, l7, l8,
    order, counts, output_v, output_l,
    N: tl.constexpr, ELEMENTS: tl.constexpr, BLOCK: tl.constexpr,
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
        route == 0, 0,
        tl.where(
            route == 1, s1,
            tl.where(
                route == 2, s2,
                tl.where(
                    route == 3, s3,
                    tl.where(
                        route == 4, s4,
                        tl.where(
                            route == 5, s5,
                            tl.where(route == 6, s6, tl.where(route == 7, s7, s8)),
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
    tl.store(
        output_v + destination * ELEMENTS + linear,
        value,
        mask=valid,
    )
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


def classify(data):
    route_flags, stats = sub._e154_fused_n512_route(data)
    if not (route_flags & 2) or not (route_flags & 128):
        raise RuntimeError(f"unexpected mixed route flags {route_flags}")
    return stats


def baseline_front(data, stats):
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
    host_counts = [int(value) for value in counts.cpu().tolist()]
    return route_ids, counts, order, packed, host_counts


def candidate_front(data, stats):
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
    cursors = torch.zeros_like(counts)
    order = torch.empty((batch,), device=data.device, dtype=torch.int64)
    _device_route_order_kernel[(batch,)](
        route_ids, counts, cursors, order, batch=batch,
        num_warps=1, num_stages=1,
    )
    packed = data.index_select(0, order)
    host_counts = [int(value) for value in counts.cpu().tolist()]
    return route_ids, counts, order, packed, host_counts


def baseline_scatter(groups_v, groups_l, order, counts):
    batch = order.shape[0]
    vectors = torch.empty((batch, 512, 512), device=order.device)
    values = torch.empty((batch, 512), device=order.device)
    begin = 0
    for count, group_v, group_l in zip(counts, groups_v, groups_l):
        end = begin + count
        destination = order[begin:end]
        vectors[destination] = group_v
        values[destination] = group_l
        begin = end
    return vectors, values


def candidate_scatter(groups_v, groups_l, order, counts_device):
    batch = order.shape[0]
    vectors = torch.empty((batch, 512, 512), device=order.device)
    values = torch.empty((batch, 512), device=order.device)
    block = 4096
    _fused_scatter_vectors_values_kernel[(batch, triton.cdiv(512 * 512, block))](
        *groups_v,
        *groups_l,
        order,
        counts_device,
        vectors,
        values,
        N=512,
        ELEMENTS=512 * 512,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return vectors, values


def measure(function, repeats=12):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    gpu_samples, wall_samples = [], []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall_begin = time.perf_counter()
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        wall_samples.append((time.perf_counter() - wall_begin) * 1e3)
        gpu_samples.append(float(begin.elapsed_time(end)))
        del output
    return {
        "gpu_median_ms": statistics.median(gpu_samples),
        "gpu_samples_ms": gpu_samples,
        "wall_median_ms": statistics.median(wall_samples),
        "wall_samples_ms": wall_samples,
    }


def profiler_sync_counts(data, stats):
    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
        record_shapes=False,
        with_stack=False,
    ) as prof:
        output = sub._mixed512_eigh_scheduled(data, stats)
        torch.cuda.synchronize()
    checked = check_implementation(data, output)
    selected = []
    needles = (
        "_local_scalar_dense", "item", "nonzero", "sort", "index_select",
        "index_put", "copy_", "to", "cudaMemcpy",
    )
    for event in prof.key_averages():
        if any(needle in event.key for needle in needles):
            selected.append(
                {
                    "name": event.key,
                    "count": event.count,
                    "cpu_time_total_us": float(event.cpu_time_total),
                    "device_time_total_us": float(event.device_time_total),
                }
            )
    selected.sort(key=lambda row: row["cpu_time_total_us"], reverse=True)
    return {"checker": list(checked), "selected_events": selected}


@torch.no_grad()
def main():
    if digest(SOURCE) != EXPECTED_HASH:
        raise RuntimeError("archive hash mismatch")
    start = environment("start")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    stats = classify(data)

    base_once = baseline_front(data, stats)
    cand_once = candidate_front(data, stats)
    base_route_ids, base_counts_device, base_order, base_packed, counts = base_once
    cand_route_ids, cand_counts_device, cand_order, cand_packed, cand_counts = cand_once
    if counts != cand_counts:
        raise RuntimeError(f"count mismatch {counts} != {cand_counts}")
    if not torch.equal(base_route_ids, cand_route_ids):
        raise RuntimeError("route ID mismatch")
    if not torch.equal(cand_route_ids[cand_order], torch.sort(cand_route_ids).values):
        raise RuntimeError("candidate order is not grouped")
    if not torch.equal(cand_packed, data.index_select(0, cand_order)):
        raise RuntimeError("candidate pack mismatch")

    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    groups_v = [
        base_packed[starts[i] : starts[i + 1]].clone() for i in range(9)
    ]
    packed_values = base_packed.diagonal(dim1=-2, dim2=-1).clone()
    groups_l = [
        packed_values[starts[i] : starts[i + 1]].clone() for i in range(9)
    ]
    baseline_output = baseline_scatter(groups_v, groups_l, base_order, counts)
    candidate_output = candidate_scatter(
        groups_v, groups_l, base_order, base_counts_device
    )
    torch.cuda.synchronize()
    scatter_equal = bool(
        torch.equal(baseline_output[0], candidate_output[0])
        and torch.equal(baseline_output[1], candidate_output[1])
    )
    if not scatter_equal:
        raise RuntimeError("fused scatter mismatch")
    del baseline_output, candidate_output, cand_packed, base_packed

    base_front_timing = measure(lambda: baseline_front(data, stats))
    candidate_front_timing = measure(lambda: candidate_front(data, stats))
    base_scatter_timing = measure(
        lambda: baseline_scatter(groups_v, groups_l, base_order, counts)
    )
    candidate_scatter_timing = measure(
        lambda: candidate_scatter(
            groups_v, groups_l, base_order, base_counts_device
        )
    )
    profile_row = profiler_sync_counts(data, stats)

    front_saving = (
        base_front_timing["gpu_median_ms"]
        - candidate_front_timing["gpu_median_ms"]
    )
    scatter_saving = (
        base_scatter_timing["gpu_median_ms"]
        - candidate_scatter_timing["gpu_median_ms"]
    )
    combined = front_saving + scatter_saving
    result = {
        "experiment": "E817 mixed512 device route descriptor and fused scatter screen",
        "measurement_source": str(SOURCE.relative_to(ROOT)),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "counts": counts,
        "correctness": {
            "route_ids_equal": True,
            "counts_equal": True,
            "candidate_order_grouped": True,
            "candidate_pack_equal": True,
            "fused_scatter_bitwise": scatter_equal,
            "full_baseline_profile_checker": profile_row["checker"],
        },
        "timing": {
            "baseline_front": base_front_timing,
            "candidate_front": candidate_front_timing,
            "baseline_scatter": base_scatter_timing,
            "candidate_scatter": candidate_scatter_timing,
            "front_saving_ms": front_saving,
            "scatter_saving_ms": scatter_saving,
            "combined_independent_upper_bound_ms": combined,
            "serious_parent_gate_ms": 6.65,
            "micro_early_close_gate_ms": 1.0,
        },
        "profiler": profile_row,
        "static_sync_sites": [
            {"line": 10324, "site": "counts_device.cpu().tolist()", "role": "dynamic group shapes"},
            {"line": 10370, "site": "band_risk.any().item()", "role": "conditional safe chase"},
            {"line": 10426, "site": "psd_risk.any().item()", "role": "conditional PSD specialist"},
            {"line": 9912, "site": "rowscale risk.any().item()", "role": "conditional exact fallback"},
            {"line": 10615, "site": "clustered torch.nonzero(risk)", "role": "dynamic repair subbatch"},
            {"line": 11289, "site": "mixed certificate safe.all().item()", "role": "dynamic exact repair"},
            {"line": 11429, "site": "generic certificate safe.all().item()", "role": "dynamic exact repair"},
            {"line": 18581, "site": "dense guard torch.nonzero(risk)", "role": "dynamic repair subbatch"}
        ],
        "descriptor_limit": (
            "The device descriptor removes route sorting but cannot remove the counts D2H sync: "
            "Python must know all nine dynamic tensor shapes before launching the existing solvers. "
            "Removing that sync requires fixed-capacity masked solvers or a persistent device scheduler."
        ),
        "environment_finish": environment("finish"),
        "finish_hash": digest(SOURCE),
        "production_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"counts={counts}",
        f"front baseline={base_front_timing['gpu_median_ms']:.6f} candidate={candidate_front_timing['gpu_median_ms']:.6f} saving={front_saving:.6f}",
        f"scatter baseline={base_scatter_timing['gpu_median_ms']:.6f} candidate={candidate_scatter_timing['gpu_median_ms']:.6f} saving={scatter_saving:.6f}",
        f"combined_independent_upper_bound={combined:.6f}ms",
        f"full_checker={profile_row['checker'][0]}",
    ]
    for row in profile_row["selected_events"]:
        lines.append(
            f"{row['name']} count={row['count']} cpu_us={row['cpu_time_total_us']:.3f} device_us={row['device_time_total_us']:.3f}"
        )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
