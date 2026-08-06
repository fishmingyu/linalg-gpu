"""E963: complete-parent oracle economics for rowscale top-512 truncation.

Generator labels are used only to establish an upper bound.  A production
candidate would need a value-derived classifier and rotation validation.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e963_mixed1024_rowscale_oracle_parent_bad6f6e3.json"
ORIGINAL = sub._mixed_1024_repeated_partitioned
ORACLE_ROWSCALE = None


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def rowscale_solve(matrix: torch.Tensor):
    top = matrix[:, :512, :512].contiguous()
    q0, l0 = sub.custom_kernel(top)
    batch, n, _ = matrix.shape
    q = torch.zeros_like(matrix)
    q[:, :512, :512] = q0
    tail = torch.arange(512, n, device=matrix.device)
    q[:, tail, tail] = 1.0
    l = torch.zeros((batch, n), device=matrix.device)
    l[:, :512] = l0
    l, order = l.sort(1)
    q = q.gather(2, order[:, None, :].expand(-1, n, -1))
    return q, l


@torch.no_grad()
def candidate(data: torch.Tensor, repeated: torch.Tensor, stats: torch.Tensor):
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    rowscale = ORACLE_ROWSCALE
    exact = ~(dense | repeated | clustered | rowscale)
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=data.dtype)
    if bool(dense.any()):
        q, l = sub._dense_1024_specialized(
            data[dense].contiguous(), low_precision_sign=True
        )
        vectors[dense], values[dense] = q, l
    if bool(repeated.any()):
        q, l = sub.mixed_repeated_krylov_eigh(
            data[repeated].contiguous(), seed_width=112
        )
        vectors[repeated], values[repeated] = q, l
    if bool(clustered.any()):
        q, l = sub._e549_clustered1024(data[clustered].contiguous())
        vectors[clustered], values[clustered] = q, l
    if bool(rowscale.any()):
        q, l = rowscale_solve(data[rowscale].contiguous())
        vectors[rowscale], values[rowscale] = q, l
    if bool(exact.any()):
        q, l = sub._e549_owned_exact1024(data[exact].contiguous())
        vectors[exact], values[exact] = q, l
    return vectors, values


@contextlib.contextmanager
def patched(enabled):
    sub._mixed_1024_repeated_partitioned = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._mixed_1024_repeated_partitioned = ORIGINAL


def elapsed(data, enabled):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    with patched(enabled):
        output = sub.custom_kernel(data)
    end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    global ORACLE_ROWSCALE
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    seed = benchmark_input_seed(770002)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    ORACLE_ROWSCALE = labels == ref._MIXED_PROFILES.index("rowscale")
    with patched(True):
        output = sub.custom_kernel(data)
    checker = list(check_implementation(data, output))
    # Warm both complete routes and alternate order.
    elapsed(data, False); elapsed(data, True); elapsed(data, True); elapsed(data, False)
    old_samples, new_samples, savings = [], [], []
    if checker[0]:
        for index in range(24):
            order = (False, True) if not index & 1 else (True, False)
            row = {enabled: elapsed(data, enabled) for enabled in order}
            old_samples.append(row[False]); new_samples.append(row[True])
            savings.append(row[False] - row[True])
    timing = {
        "base_median_ms": statistics.median(old_samples),
        "candidate_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": len(savings),
        "base_samples_ms": old_samples,
        "candidate_samples_ms": new_samples,
        "paired_savings_ms": savings,
    } if savings else None
    result = {
        "experiment": "E963 oracle rowscale top512 complete parent",
        "submission_sha256": observed,
        "rowscale_count": int(ORACLE_ROWSCALE.sum()),
        "checker": checker,
        "timing": timing,
        "decision": "CONTINUE_CLASSIFIER" if timing and timing["paired_saving_median_ms"] >= 1.0 else "NO_GO",
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
