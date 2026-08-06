"""Fresh nested and CUDA-launch profile for Full13 nearrank1024."""

from __future__ import annotations

from collections import defaultdict
import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "a5d894d4c2cd5b5cffb513922d158989729628ac9febc2043d7e1bf0592819a6"
EXPECTED_GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"
OUTPUT = ROOT / "results/e783_nearrank_profile.json"
LOG = ROOT / "results/e783_nearrank_profile.log"
NAMES = (
    "_e094_fused_n1024_route",
    "_nearrank1024_eigh",
    "nearrank1024_qr_candidate",
    "cholesky_orthonormalize",
    "compact_wy_orthogonalize_1024x384",
    "_nearrank_complete_qr768",
    "nearrank_positive768_candidate",
    "spectral_split_fast_cholesky",
    "_asymmetric_split_finish",
    "_nearrank_recursive_orthogonalize",
    "_rankdef_cqr192",
    "_rankdef_right_solve192",
    "_rankdef_cqr96",
    "_rankdef_right_solve96",
    "_e204_rankdef_n96_eigh",
    "_tensor_wy_backtransform_saved_",
    "_certify_eigh_output",
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage):
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {actual}")


def environment(stage):
    watchdog(stage)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU3: {uuid}")
    if current != default:
        raise RuntimeError("default stream required")
    text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU3 process at {stage}: {foreign}")
    return {
        "stage": stage,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


def matrix():
    return generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def nested_profile(data):
    records = []
    originals = {}
    depth = {"value": 0}
    sequence = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            local_depth = depth["value"]
            local_sequence = sequence["value"]
            sequence["value"] += 1
            depth["value"] += 1
            begin.record()
            output = __original(*args, **kwargs)
            end.record()
            depth["value"] -= 1
            records.append(
                {
                    "sequence": local_sequence,
                    "depth": local_depth,
                    "name": __name,
                    "shape": shape,
                    "begin": begin,
                    "end": end,
                }
            )
            return output

        setattr(sub, name, wrapped)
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
    checked = check_implementation(data, output)
    rows = []
    for record in sorted(records, key=lambda row: row["sequence"]):
        rows.append(
            {
                key: value
                for key, value in record.items()
                if key not in ("begin", "end")
            }
            | {"milliseconds": float(record["begin"].elapsed_time(record["end"]))}
        )
    return {
        "total_ms": float(total_begin.elapsed_time(total_end)),
        "checker": list(checked),
        "calls": rows,
    }


@torch.no_grad()
def cuda_launch_profile(data):
    from torch.profiler import ProfilerActivity, profile

    with profile(
        activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA),
        record_shapes=True,
    ) as profiler:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    checked = check_implementation(data, output)
    aggregate = defaultdict(lambda: {"count": 0, "device_time_us": 0.0})
    for event in profiler.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        row = aggregate[event.name]
        row["count"] += 1
        row["device_time_us"] += float(event.device_time_total)
    rows = [
        {
            "name": name,
            "count": row["count"],
            "device_time_ms": row["device_time_us"] / 1000.0,
            "mean_device_us": row["device_time_us"] / row["count"],
        }
        for name, row in aggregate.items()
    ]
    rows.sort(key=lambda row: row["device_time_ms"], reverse=True)
    return {"checker": list(checked), "cuda_events": rows}


@torch.no_grad()
def main():
    env_start = environment("start")
    data = matrix()
    warm = sub.custom_kernel(data)
    warm_check = check_implementation(data, warm)
    if not warm_check[0]:
        raise RuntimeError(warm_check[1])
    torch.cuda.synchronize()
    samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(12)]
    nested = nested_profile(data)
    launches = cuda_launch_profile(data)
    result = {
        "experiment": "E783 fresh nearrank1024 nested/launch profile",
        "submission_sha256": EXPECTED_HASH,
        "environment_start": env_start,
        "environment_finish": environment("finish"),
        "parent12": {
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        },
        "nested": nested,
        "launches": launches,
        "submission_modified": False,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"parent12 median={result['parent12']['median_ms']:.6f}",
        f"nested total={nested['total_ms']:.6f} check={nested['checker'][0]}",
    ]
    for row in nested["calls"]:
        lines.append(
            f"{'  ' * row['depth']}{row['sequence']:03d} {row['name']} "
            f"shape={row['shape']} ms={row['milliseconds']:.6f}"
        )
    lines.append("CUDA_TOP")
    for row in launches["cuda_events"][:80]:
        lines.append(
            f"{row['device_time_ms']:.6f}ms count={row['count']} "
            f"mean={row['mean_device_us']:.3f}us {row['name']}"
        )
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
