"""E879: identity-aware one-GEMM dense2048 root complement seed."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import inspect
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
EXPECTED_HASH = "ca34738d2578bd97ab6b23bdc259a8934f91cab5532bd3db551473af60b05211"
OUTPUT = ROOT / "results/e879_dense2048_direct_complement_ca34738d.json"
ORIGINAL = sub._asymmetric_split_finish
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _asymmetric_split_finish(",
        "def e879_asymmetric_split_finish(", 1,
    )
    old = '''    else:
        high_projector = eye - low_projector
        high = eye[:, :, rank:].clone()
        torch.set_float32_matmul_precision(previous)
        for _ in range(high_iterations):
            high = high_projector @ high
            if normalize_high:
                normalize_columns_(high)
        torch.set_float32_matmul_precision("highest")
        high -= low @ (low.mT @ high)
'''
    new = '''    else:
        if n == 2048 and rank == 1024:
            # E2 is the trailing coordinate frame.  E2.T @ low is exactly
            # low_bottom, so form (I-low*low.T)E2 with one GEMM instead of a
            # high-projector application followed by two cross GEMMs.
            high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
        else:
            high_projector = eye - low_projector
            high = eye[:, :, rank:].clone()
            torch.set_float32_matmul_precision(previous)
            for _ in range(high_iterations):
                high = high_projector @ high
                if normalize_high:
                    normalize_columns_(high)
            torch.set_float32_matmul_precision("highest")
            high -= low @ (low.mT @ high)
'''
    if source.count(old) != 1:
        raise RuntimeError("root complement template changed")
    namespace = dict(sub.__dict__)
    exec(compile(source.replace(old, new, 1), __file__, "exec"), namespace)
    return namespace["e879_asymmetric_split_finish"]


CANDIDATE = build_candidate()


@contextmanager
def patched(enabled):
    sub._asymmetric_split_finish = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL


def matrix_for(rotation=None):
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def parent(matrix, enabled, audit=False):
    exact = []
    def wrapper(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact.append(int(value.shape[0]))
        return ORIGINAL_EIGH(value, *args, **kwargs)
    if audit:
        torch.linalg.eigh = wrapper
    try:
        with patched(enabled):
            output = sub.custom_kernel(matrix)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, pairs=24):
    base = lambda: parent(matrix, False)[0]
    trial = lambda: parent(matrix, True)[0]
    for fn in (base, trial, trial, base):
        out = fn(); del out
    torch.cuda.synchronize()
    bs, cs, savings = [], [], []
    for index in range(pairs):
        order = (("base", base), ("candidate", trial))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        bs.append(row["base"]); cs.append(row["candidate"])
        savings.append(row["base"] - row["candidate"])
    return {
        "pairs": pairs,
        "base_median_ms": statistics.median(bs),
        "candidate_median_ms": statistics.median(cs),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "base_samples_ms": bs,
        "candidate_samples_ms": cs,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    actual = matrix_for()
    base, be = parent(actual, False, True)
    trial, te = parent(actual, True, True)
    result = {
        "experiment": "E879 dense2048 one-GEMM direct complement",
        "source_hash": observed,
        "actual": {
            "baseline_check": check_implementation(actual, base),
            "candidate_check": check_implementation(actual, trial),
            "baseline_exact_batches": be,
            "candidate_exact_batches": te,
        },
        "rotations": [],
    }
    safe = bool(
        result["actual"]["baseline_check"][0]
        and result["actual"]["candidate_check"][0]
        and sum(te) <= sum(be)
    )
    print("actual", result["actual"], flush=True)
    if safe:
        timing = paired(actual)
        result["parent_timing"] = timing
        print("timing", timing, flush=True)
    else:
        result["parent_timing"] = None
    if safe and result["parent_timing"]["paired_saving_median_ms"] >= 0.30:
        for rotation in ROTATIONS:
            matrix = matrix_for(rotation)
            b, be = parent(matrix, False, True)
            t, te = parent(matrix, True, True)
            row = {
                "rotation": rotation,
                "baseline_check": check_implementation(matrix, b),
                "candidate_check": check_implementation(matrix, t),
                "baseline_exact_batches": be,
                "candidate_exact_batches": te,
            }
            row["passed"] = bool(
                row["baseline_check"][0] and row["candidate_check"][0]
                and sum(te) <= sum(be)
            )
            result["rotations"].append(row)
            safe &= row["passed"]
            print("rotation", row, flush=True)
            if not safe:
                break
    timing = result["parent_timing"]
    result["decision"] = (
        "PROMOTE" if safe and timing
        and timing["paired_saving_median_ms"] >= 0.30
        and timing["wins"] >= 18
        and len(result["rotations"]) == len(ROTATIONS)
        else "NO_GO"
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("decision", result["decision"], flush=True)


if __name__ == "__main__":
    main()
