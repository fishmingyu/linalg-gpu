"""E957: reuse the guarded dense1024 recursive solver for mixed exact rows.

The heterogeneous router already removes dense-scaled, repeated-spectrum,
and tightly clustered rows.  E953 still sends the remaining rows through the
robust B32 two-stage solver.  Current dense1024 recursion is both much faster
and, on this residual domain, has very large invariant margins.  This script
patches only the exact leaf in-process and validates full mixed parents.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "c7652c1325936216cb48dd24a028f9efbbc04b75ee7946925983053d142256e4"
OUTPUT = ROOT / "results/e957_mixed1024_exact_recursive_c7652c13.json"
ORIGINAL = sub._e549_owned_exact1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate_exact(matrix: torch.Tensor):
    return sub._dense_1024_specialized(
        matrix,
        low_precision_sign=True,
        leaf_eigh_fn=sub._e507_dense1024_leaf_eigh_skip_newton,
        child_complete_qr=True,
    )


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e549_owned_exact1024 = candidate_exact if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def exact_subset(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return data[~(dense | repeated | clustered)].contiguous()


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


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


def paired(base, candidate, pairs=20):
    base(); candidate(); candidate(); base(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        if index & 1:
            new = elapsed(candidate); old = elapsed(base)
        else:
            old = elapsed(base); new = elapsed(candidate)
        a.append(old); b.append(new); savings.append(old - new)
    return {
        "base_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": a,
        "candidate_samples_ms": b,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    data = matrix_for()
    exact = exact_subset(data)
    exact_output = candidate_exact(exact)
    exact_checker = list(check_implementation(exact, exact_output))
    full_output = parent(data, True)
    parent_checker = list(check_implementation(data, full_output))
    result = {
        "experiment": "E957 mixed1024 exact subgroup via dense recursion",
        "submission_sha256": observed,
        "exact_batch": int(exact.shape[0]),
        "exact_checker": exact_checker,
        "parent_checker": parent_checker,
        "exact_timing": None,
        "parent_timing": None,
        "rotations": [],
        "decision": "CORRECTNESS_GATE",
    }
    if exact_checker[0] and parent_checker[0]:
        result["exact_timing"] = paired(
            lambda: ORIGINAL(exact), lambda: candidate_exact(exact), pairs=16
        )
        result["parent_timing"] = paired(
            lambda: parent(data, False), lambda: parent(data, True), pairs=20
        )
        if result["parent_timing"]["paired_saving_median_ms"] >= 1.0:
            for rotation in (
                17, 5907, 99173, 20260703, 3, 42,
                123, 1729, 8675309, 271828, 314159,
            ):
                local = matrix_for(rotation)
                checker = list(check_implementation(local, parent(local, True)))
                result["rotations"].append(
                    {"rotation": rotation, "checker": checker}
                )
                if not checker[0]:
                    break
            result["decision"] = (
                "PROMOTE"
                if len(result["rotations"]) == 11
                and all(x["checker"][0] for x in result["rotations"])
                else "ROTATION_GATE"
            )
        else:
            result["decision"] = "NO_GO_PARENT"
    result["submission_sha256_at_finish"] = source_hash()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
