"""Parent A/B for device-caching repeated solver Walsh seeds."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "1e6952cb6d844ec6d0f3b150e3cab388d596e3436bbb01ff217b6767cc34e161"
OUTPUT = ROOT / "results/e743_repeated_seed_cache.json"
ORIGINAL_PROBES = sub._mixed_walsh_probes
CACHE = {}


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def cached_probes(n, count, device):
    key = (device.type, device.index, n, count)
    value = CACHE.get(key)
    if value is None:
        value = ORIGINAL_PROBES(n, count, device)
        CACHE[key] = value
    return value


@contextlib.contextmanager
def cached(enabled):
    sub._mixed_walsh_probes = cached_probes if enabled else ORIGINAL_PROBES
    try:
        yield
    finally:
        sub._mixed_walsh_probes = ORIGINAL_PROBES


@torch.no_grad()
def stage(data, enabled):
    with cached(enabled):
        return sub.mixed_repeated_krylov_eigh(data, seed_width=40)


@torch.no_grad()
def parent(data, enabled):
    with cached(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    output = function()
    stop.record()
    stop.synchronize()
    value = float(start.elapsed_time(stop))
    del output
    return value


def paired(old, new, pairs):
    for fn in (old, new, new, old):
        output = fn()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("production", old), ("candidate", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn)
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(x > 0 for x in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    matrix = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    local = matrix[
        sub.mixed_profile_masks(matrix)["repeated"]
    ].contiguous()
    # Warm the persistent cache outside all timing intervals.
    cached_probes(512, 40, matrix.device)
    old_output = stage(local, False)
    new_output = stage(local, True)
    bitwise = bool(
        torch.equal(old_output[0], new_output[0])
        and torch.equal(old_output[1], new_output[1])
    )
    check = check_implementation(local, new_output)
    stage_timing = paired(
        lambda: stage(local, False), lambda: stage(local, True), 24
    )
    parent_timing = paired(
        lambda: parent(matrix, False), lambda: parent(matrix, True), 32
    )
    result = {
        "experiment": "E743 repeated Walsh seed cache",
        "submission_sha256": source_hash(),
        "bitwise": bitwise,
        "check": check,
        "stage_timing": stage_timing,
        "parent_timing": parent_timing,
        "decision": "GO" if (
            bitwise and check[0]
            and parent_timing["median_paired_saving_ms"] >= 0.1
            and parent_timing["candidate_wins"] >= 24
        ) else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
