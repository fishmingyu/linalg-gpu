"""E888: extend E879's one-GEMM complement to dense2048's n1024 children."""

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
EXPECTED = "c2a2cdf3822a372b0a3fcbf5565ae0314768d371eea03f1ce195ee1913548896"
OUTPUT = ROOT / "results/e888_dense2048_child_direct_complement_c2a2cdf3.json"
ORIGINAL = sub._asymmetric_split_finish
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


def candidate():
    source = inspect.getsource(ORIGINAL)
    if source.count("n > 1024") != 1:
        raise RuntimeError("direct-complement gate changed")
    source = source.replace(
        "def _asymmetric_split_finish(",
        "def e888_asymmetric_split_finish(",
        1,
    ).replace("n > 1024", "n >= 1024", 1)
    namespace = dict(sub.__dict__)
    exec(compile(source, __file__, "exec"), namespace)
    return namespace["e888_asymmetric_split_finish"]


CANDIDATE = candidate()


@contextmanager
def patched(enabled):
    sub._asymmetric_split_finish = CANDIDATE if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL


def matrix(rotation=None):
    seed = benchmark_input_seed(224466) if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, seed, "dense")


@torch.no_grad()
def call(data, enabled, audit=False):
    exact = []

    def eigh(value, *args, **kwargs):
        if value.shape[-1] == 2048:
            exact.append(int(value.shape[0]))
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = eigh
    try:
        with patched(enabled):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def elapsed(data, enabled):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, _ = call(data, enabled)
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main():
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED:
        raise RuntimeError("source drift")
    data = matrix()
    base, base_exact = call(data, False, True)
    trial, trial_exact = call(data, True, True)
    actual = {
        "baseline_checker": list(check_implementation(data, base)),
        "candidate_checker": list(check_implementation(data, trial)),
        "baseline_exact": base_exact,
        "candidate_exact": trial_exact,
    }
    del base, trial
    safe = bool(
        actual["baseline_checker"][0]
        and actual["candidate_checker"][0]
        and sum(trial_exact) <= sum(base_exact)
    )
    samples = {"production": [], "candidate": []}
    savings = []
    if safe:
        for enabled in (False, True, True, False) * 2:
            output, _ = call(data, enabled)
            del output
        torch.cuda.synchronize()
        for pair in range(24):
            order = (("production", False), ("candidate", True))
            if pair & 1:
                order = tuple(reversed(order))
            local = {}
            for label, enabled in order:
                value = elapsed(data, enabled)
                samples[label].append(value)
                local[label] = value
            savings.append(local["production"] - local["candidate"])
    timing = {
        "production_median_ms": statistics.median(samples["production"]) if savings else None,
        "candidate_median_ms": statistics.median(samples["candidate"]) if savings else None,
        "paired_saving_median_ms": statistics.median(savings) if savings else None,
        "wins": sum(value > 0 for value in savings),
        "pairs": len(savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }
    rotations = []
    if safe and statistics.median(savings) >= 0.3:
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            output, exact = call(rotated, True, True)
            row = {
                "rotation": rotation,
                "checker": list(check_implementation(rotated, output)),
                "exact": exact,
            }
            rotations.append(row)
            safe &= bool(row["checker"][0] and not exact)
            del rotated, output
            if not safe:
                break
    decision = bool(
        safe and timing["paired_saving_median_ms"] >= 0.3
        and timing["wins"] >= 18 and len(rotations) == len(ROTATIONS)
    )
    result = {
        "experiment": "E888 dense2048 child identity complement",
        "source_sha256": EXPECTED,
        "change": "extend n>1024 direct-complement gate to n>=1024",
        "actual": actual,
        "timing": timing,
        "rotations": rotations,
        "decision": "PROMOTE" if decision else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
