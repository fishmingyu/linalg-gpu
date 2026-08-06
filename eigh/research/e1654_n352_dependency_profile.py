"""E1654: source-locked E1632 n352 split/CQR dependency ledger."""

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


EXPECTED = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
OUTPUT = ROOT / "results/e1654_n352_dependency_profile.json"
NAMES = (
    "_e133_n352_probe",
    "_e096_fused_lanczos3",
    "_e202_n352_symmetric_sign",
    "_e202_n352_symmetric_square",
    "_e202_n352_cqr176",
    "_e202_n352_low_only_split",
    "_e202_n352_child176_eigh",
    "_e202_small_n352_eigh",
    "_small_n24_eigh",
)


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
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
    stack = []
    ordinal = {name: 0 for name in NAMES}
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            call_id = ordinal[__name]
            ordinal[__name] += 1
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            shape = (
                list(args[0].shape)
                if args and isinstance(args[0], torch.Tensor)
                else None
            )
            depth = len(stack)
            stack.append(__name)
            begin.record()
            try:
                output = __original(*args, **kwargs)
            finally:
                stack.pop()
            end.record()
            records.append((depth, __name, call_id, shape, begin, end))
            return output

        setattr(sub, name, wrapped)
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    rows = [
        {
            "depth": depth,
            "name": name,
            "call_id": call_id,
            "shape": shape,
            "milliseconds": float(begin.elapsed_time(end)),
        }
        for depth, name, call_id, shape, begin, end in records
    ]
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
        {"name": name, "count": count, "milliseconds": milliseconds}
        for name, (count, milliseconds) in aggregate.items()
    ]
    rows.sort(key=lambda row: row["milliseconds"], reverse=True)
    return output, rows


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(
        40, 352, 1, benchmark_input_seed(123456), "dense"
    )
    warm = sub.custom_kernel(data)
    torch.cuda.synchronize()
    warm_checker = list(check_implementation(data, warm))
    del warm

    samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(24)]
    nested_output, calls = nested(data)
    profiled_output, kernels = cuda_kernels(data)
    result = {
        "experiment": "E1654 E1632 n352 split/CQR dependency profile",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "warm_checker": warm_checker,
        "nested_checker": list(check_implementation(data, nested_output)),
        "profile_checker": list(check_implementation(data, profiled_output)),
        "parent_median_ms": statistics.median(samples),
        "parent_samples_ms": samples,
        "calls": calls,
        "top_cuda_kernels": kernels[:80],
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
