"""E806: fuse (I-P) column selection in the geometric n352 split."""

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


EXPECTED_HASH = "1d098138c55169f9136dda529560c5fb50e565ba132e835d9225876668255c0d"
OUTPUT = ROOT / "results/e806_geometric_high_gather_ab.json"
FUSED = sub._gather_identity_minus_columns


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def old_gather(matrix, indices):
    batch, n, _ = matrix.shape
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    high = eye - matrix
    return high.gather(
        2, indices[:, None, :].expand(-1, n, -1)
    ).contiguous()


@contextlib.contextmanager
def patched(candidate: bool):
    sub._gather_identity_minus_columns = FUSED if candidate else old_gather
    try:
        yield
    finally:
        sub._gather_identity_minus_columns = FUSED


@torch.no_grad()
def call(data, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(780007),
        "lapack_dense_geometric_spectrum",
    )
    old_output = call(data, False)
    new_output = call(data, True)
    call(data, False); call(data, True); call(data, True); call(data, False)
    torch.cuda.synchronize()
    old_samples, new_samples, savings = [], [], []
    for index in range(24):
        order = ((False, False), (True, True))
        if index & 1:
            order = tuple(reversed(order))
        pair = {}
        for label, candidate in order:
            pair[label] = elapsed(lambda c=candidate: call(data, c))
        old_samples.append(pair[False]); new_samples.append(pair[True])
        savings.append(pair[False] - pair[True])
    result = {
        "experiment": "E806 geometric fused high-column gather",
        "submission_sha256": EXPECTED_HASH,
        "old_checker": list(check_implementation(data, old_output)),
        "new_checker": list(check_implementation(data, new_output)),
        "vectors_bitwise": bool(torch.equal(old_output[0], new_output[0])),
        "values_bitwise": bool(torch.equal(old_output[1], new_output[1])),
        "old_median_ms": statistics.median(old_samples),
        "new_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(value > 0 for value in savings),
        "old_samples_ms": old_samples,
        "new_samples_ms": new_samples,
        "paired_savings_ms": savings,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
