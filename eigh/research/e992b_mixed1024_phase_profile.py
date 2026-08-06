"""E992b source-locked mixed1024 subgroup/phase profile on actual seed."""

from __future__ import annotations

from collections import Counter
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


EXPECTED_HASH = "74d6b9f36e8e5399b4eb4442db3d45e0da7de20e0b8377a1a6419d63a21caab7"
OUTPUT = ROOT / "results/e992b_mixed1024_phase_profile_74d6b9f3.json"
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
)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed).cpu().tolist()
    counts = Counter(ref._MIXED_PROFILES[index] for index in labels)
    warm = sub.custom_kernel(data)
    warm_checker = list(check_implementation(data, warm))
    del warm

    records = []
    originals = {}
    depth = {"value": 0}
    for name in NAMES:
        original = getattr(sub, name, None)
        if original is None:
            continue
        originals[name] = original

        @functools.wraps(original)
        def wrapped(*args, __name=name, __original=original, **kwargs):
            begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
            shape = list(args[0].shape) if args and isinstance(args[0], torch.Tensor) else None
            local_depth = depth["value"]
            depth["value"] += 1
            begin.record(); result = __original(*args, **kwargs); end.record()
            depth["value"] -= 1
            records.append((local_depth, __name, shape, begin, end))
            return result

        setattr(sub, name, wrapped)
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    try:
        begin.record(); output = sub.custom_kernel(data); end.record(); end.synchronize()
    finally:
        for name, original in originals.items():
            setattr(sub, name, original)
    checker = list(check_implementation(data, output))
    calls = [
        {"depth": d, "name": n, "shape": s, "ms": float(a.elapsed_time(b))}
        for d, n, s, a, b in records
    ]
    subgroup_names = {
        "_dense_1024_specialized",
        "mixed_repeated_krylov_eigh",
        "_e549_clustered1024",
        "_e549_owned_exact1024",
    }
    partition = next(item for item in calls if item["name"] == "_mixed_1024_repeated_partitioned")
    subgroup_sum = sum(item["ms"] for item in calls if item["name"] in subgroup_names)
    parent_samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(12)]
    result = {
        "experiment": "E992b current mixed1024 phase/subgroup profile",
        "submission_sha256": digest,
        "actual_seed": seed,
        "profile_counts": dict(counts),
        "warm_checker": warm_checker,
        "profile_checker": checker,
        "instrumented_parent_ms": float(begin.elapsed_time(end)),
        "calls": calls,
        "partition_exclusive_ms": partition["ms"] - subgroup_sum,
        "parent_samples_ms": parent_samples,
        "parent_median_ms": statistics.median(parent_samples),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
