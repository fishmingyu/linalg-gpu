"""E784 fresh nested phase, CUDA launch, and fixed-wave dense1024 profile."""

from __future__ import annotations

from collections import defaultdict
import functools
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation
from research import e739_dense1024_steps_cqr_combo as harness
from utils import clear_l2_cache


EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e815_dense1024_phase_profile.json"
LOG = ROOT / "results/e815_dense1024_phase_profile.log"
NAMES = (
    "_e094_fused_n1024_route",
    "_dense_1024_specialized",
    "dense512_manual_eigh",
    "spectral_split_fast_cholesky",
    "_asymmetric_split_finish",
    "_e189_fused_n1024_lanczos3",
    "_e192_fused_n512_lanczos5",
    "_e084_cholesky_orthonormalize512",
    "_e084_cholesky_orthonormalize256",
    "_e084_factor512",
    "_e084_solve512",
    "_e507_dense1024_leaf_eigh_skip_newton",
    "repair_twisted256_adjacent",
    "_tensor_wy_backtransform_saved_",
    "_certify_eigh_output",
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"submission drift at {stage}: {observed}")


def environment(stage):
    watchdog(stage)
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ], text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == str(props.uuid)
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign process: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": str(props.uuid),
        "sm_count": props.multi_processor_count,
        "shared_memory_per_sm": props.shared_memory_per_multiprocessor,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    result = float(begin.elapsed_time(end))
    del output
    return result


@torch.no_grad()
def nested(data):
    records = []
    originals = {}
    sequence = {"value": 0}
    depth = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapper(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            row = {
                "sequence": sequence["value"],
                "depth": depth["value"],
                "name": __name,
                "shape": (
                    list(args[0].shape)
                    if args and isinstance(args[0], torch.Tensor)
                    else None
                ),
                "begin": begin,
                "end": end,
            }
            sequence["value"] += 1
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append(row)
            return output

        setattr(sub, name, wrapper)
    total_begin = torch.cuda.Event(enable_timing=True)
    total_end = torch.cuda.Event(enable_timing=True)
    try:
        total_begin.record()
        output = sub.custom_kernel(data)
        total_end.record()
        total_end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    check = check_implementation(data, output)
    calls = []
    for row in sorted(records, key=lambda item: item["sequence"]):
        calls.append({
            key: value for key, value in row.items()
            if key not in ("begin", "end")
        } | {"milliseconds": float(row["begin"].elapsed_time(row["end"]))})
    return {
        "total_ms": float(total_begin.elapsed_time(total_end)),
        "checker": list(check),
        "calls": calls,
    }


@torch.no_grad()
def launches(data):
    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
        record_shapes=True,
    ) as profiler:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    check = check_implementation(data, output)
    aggregate = defaultdict(lambda: {"count": 0, "microseconds": 0.0})
    for event in profiler.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        row = aggregate[event.name]
        row["count"] += 1
        row["microseconds"] += float(event.device_time_total)
    rows = [{
        "name": name,
        "count": row["count"],
        "device_time_ms": row["microseconds"] / 1000.0,
        "mean_device_us": row["microseconds"] / row["count"],
    } for name, row in aggregate.items()]
    rows.sort(key=lambda row: row["device_time_ms"], reverse=True)
    return {"checker": list(check), "cuda_events": rows}


@torch.no_grad()
def main():
    env_start = environment("startup")
    data = harness.matrix_for()
    warm = sub.custom_kernel(data)
    warm_check = check_implementation(data, warm)
    if not warm_check[0]:
        raise RuntimeError(warm_check[1])
    del warm
    torch.cuda.synchronize()
    samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(12)]
    nested_result = nested(data)
    launch_result = launches(data)
    sm_count = env_start["sm_count"]
    leaf_batch = 240
    wave = {
        "root_split": {
            "batch": 60, "n": 1024,
            "dependency": "must finish before child split",
        },
        "child_split": {
            "batch": 120, "n": 512,
            "dependency": "must finish before n256 leaf wave",
        },
        "leaf_reduce": {
            "batch": leaf_batch, "n": 256,
            "grid_ctas": leaf_batch,
            "threads_per_cta": 1024,
            "dynamic_shared_bytes": sub._E208_REDUCE256_SHARED_BYTES,
            "shared_ctas_per_sm_upper_bound": (
                env_start["shared_memory_per_sm"]
                // sub._E208_REDUCE256_SHARED_BYTES
            ),
            "resident_ctas_per_sm_upper_bound": 1,
            "full_wave_capacity": sm_count,
            "wave_count": math.ceil(leaf_batch / sm_count),
            "last_wave_ctas": leaf_batch - sm_count,
            "adjacent_owners": [
                "e743_dense1024_twisted256_s20",
                "repair_twisted256_adjacent",
                "8 compact-WY replay launches",
            ],
        },
        "closed_prior_work": [
            "E743 leaf steps20",
            "E750 guarded root CQR ownership",
            "E714 child sign7",
        ],
    }
    result = {
        "experiment": "E815 fresh pure-dense1024 phase/batch-wave profile",
        "submission_sha256": EXPECTED_HASH,
        "relative_to_candidate_baseline": (
            "a5d894 global CQR in-place diagonal ridge"
        ),
        "environment_start": env_start,
        "environment_finish": environment("finish"),
        "parent12": {
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        },
        "nested": nested_result,
        "launches": launch_result,
        "fixed_wave_audit": wave,
        "submission_modified": False,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"parent12 median={result['parent12']['median_ms']:.6f}",
        f"nested total={nested_result['total_ms']:.6f} "
        f"check={nested_result['checker'][0]}",
    ]
    for row in nested_result["calls"]:
        lines.append(
            f"{'  ' * row['depth']}{row['sequence']:03d} {row['name']} "
            f"shape={row['shape']} ms={row['milliseconds']:.6f}"
        )
    lines.append("CUDA_TOP")
    for row in launch_result["cuda_events"][:80]:
        lines.append(
            f"{row['device_time_ms']:.6f}ms count={row['count']} "
            f"mean={row['mean_device_us']:.3f}us {row['name']}"
        )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
