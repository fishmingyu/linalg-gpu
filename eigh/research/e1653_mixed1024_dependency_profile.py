"""E1653: source-locked E1632 mixed1024 dependency and kernel ledger.

Read-only instrumentation.  All launches stay on the caller's default queue;
``submission.py`` is never edited.
"""

from __future__ import annotations

from collections import Counter, defaultdict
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

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


EXPECTED = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
OUTPUT = ROOT / "results/e1653_mixed1024_dependency_profile.json"
NAMES = (
    "_e094_fused_n1024_route",
    "_mixed_1024_repeated_partitioned",
    "_dense_1024_specialized",
    "mixed_repeated_krylov_eigh",
    "_e549_clustered1024",
    "_e549_owned_exact1024",
    "_e549_native_band32_mask",
    "dense_to_band32",
    "_e549_band32_to_tridiagonal_n1024",
    "_e549_tridiag_solve1024",
    "_e549_sparse_wy1024_replay",
    "dense_panel_backtransform",
    "_e1378_exact1024_gram_affine_risk",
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
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed).cpu().tolist()
    counts = Counter(ref._MIXED_PROFILES[index] for index in labels)

    warm = sub.custom_kernel(data)
    torch.cuda.synchronize()
    warm_checker = list(check_implementation(data, warm))
    del warm

    samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(16)]
    nested_output, calls = nested(data)
    profiled_output, kernels = cuda_kernels(data)
    result = {
        "experiment": "E1653 E1632 mixed1024 dependency profile",
        "submission_sha256": digest(),
        "actual_seed": seed,
        "profile_counts": dict(counts),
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
