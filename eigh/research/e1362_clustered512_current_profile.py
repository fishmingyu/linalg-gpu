"""E1362: current E1344 clustered512 nested phase and CUDA-kernel profile."""

from __future__ import annotations

from collections import defaultdict
import functools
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


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1362_clustered512_current_profile.json"
NAMES = (
    "clustered_low_projector_512",
    "cholesky_orthonormalize",
    "block_inverse_triangular_solve",
    "clustered_pack_qr_seed176",
    "_clustered_qr_active176_compact",
    "_clustered_qr_active176",
    "_clustered_guard8",
    "_clustered512_eigh_qr",
)


def event_ms(function):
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


@torch.no_grad()
def nested(data):
    originals = {}
    records = []
    depth = {"value": 0}
    ordinal = {name: 0 for name in NAMES}
    for name in NAMES:
        original = getattr(sub, name)
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            call_id = ordinal[__name]
            ordinal[__name] += 1
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            local_depth = depth["value"]
            depth["value"] += 1
            begin.record()
            try:
                output = __original(*args, **kwargs)
            finally:
                depth["value"] -= 1
            end.record()
            records.append((local_depth, __name, call_id, shape, begin, end))
            return output

        setattr(sub, name, wrapped)
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    rows = []
    for local_depth, name, call_id, shape, begin, end in records:
        rows.append({
            "depth": local_depth,
            "name": name,
            "call_id": call_id,
            "shape": shape,
            "milliseconds": float(begin.elapsed_time(end)),
        })
    return output, rows


@torch.no_grad()
def cuda_kernels(data):
    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += float(event.device_time_total) / 1000.0
    rows = [
        {"name": name, "count": value[0], "milliseconds": value[1]}
        for name, value in aggregate.items()
    ]
    rows.sort(key=lambda row: row["milliseconds"], reverse=True)
    return output, rows


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(640, 512, 0, benchmark_input_seed(770004), "clustered")
    warm = sub.custom_kernel(data)
    torch.cuda.synchronize()
    warm_checker = list(check_implementation(data, warm))
    samples = [event_ms(lambda: sub.custom_kernel(data)) for _ in range(16)]
    nested_output, calls = nested(data)
    profiled_output, kernels = cuda_kernels(data)
    result = {
        "experiment": "E1362 current E1344 clustered512 profile",
        "submission_sha256": digest,
        "warm_checker": warm_checker,
        "nested_checker": list(check_implementation(data, nested_output)),
        "profile_checker": list(check_implementation(data, profiled_output)),
        "parent_median_ms": statistics.median(samples),
        "parent_samples_ms": samples,
        "calls": calls,
        "top_cuda_kernels": kernels[:70],
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
