"""E1006b closure: compare the existing owned n256 CQR asset at LAPACK root."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f"
OUTPUT = ROOT / "results/e1006b_lapack_root_owned_closure_5d7b5c06.json"
ORIGINAL = sub.cholesky_orthonormalize
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ROTATIONS = (271828, 17, 5907, 99173)


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@contextmanager
def patched(candidate, audit=False):
    calls = 0
    fallback = {"calls": 0, "rows": 0}

    def cqr(value, **kwargs):
        nonlocal calls
        if value.shape[-2:] == (512, 256) and calls == 0:
            calls += 1
            if candidate:
                return sub._e084_cholesky_orthonormalize256(value, **kwargs)
        return ORIGINAL(value, **kwargs)

    def safe(value):
        fallback["calls"] += 1
        fallback["rows"] += int(value.shape[0])
        return ORIGINAL_SAFE(value)

    sub.cholesky_orthonormalize = cqr
    if audit:
        sub._lapack_even_safe_solver = safe
    try:
        yield fallback
    finally:
        sub.cholesky_orthonormalize = ORIGINAL
        sub._lapack_even_safe_solver = ORIGINAL_SAFE


@torch.no_grad()
def call(data, candidate, audit=False):
    with patched(candidate, audit) as fallback:
        output = sub.custom_kernel(data)
    return output, dict(fallback)


def elapsed(function):
    clear_l2_cache(); torch.cuda.synchronize()
    begin = time.perf_counter_ns(); output = function(); torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def measure(function, repeats=20):
    for _ in range(3):
        output = function(); del output
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def paired(data, pairs=24):
    for candidate in (False, True, True, False):
        output, _ = call(data, candidate); del output
    samples = {"production": [], "candidate": []}; savings = []; fallbacks = []
    for index in range(pairs):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for candidate in order:
            label = "candidate" if candidate else "production"
            clear_l2_cache(); torch.cuda.synchronize(); begin = time.perf_counter_ns()
            output, fallback = call(data, candidate, True); torch.cuda.synchronize()
            row[label] = (time.perf_counter_ns() - begin) / 1.0e6
            samples[label].append(row[label]); del output
            if candidate: fallbacks.append(fallback["rows"])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "candidate_fallback_rows": fallbacks,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED: raise RuntimeError("source drift")
    data = matrix_for()
    captured = None; kwargs_out = None
    def capture(value, **kwargs):
        nonlocal captured, kwargs_out
        if value.shape[-2:] == (512, 256) and captured is None:
            captured = value.detach().clone(); kwargs_out = dict(kwargs)
        return ORIGINAL(value, **kwargs)
    sub.cholesky_orthonormalize = capture
    try: baseline = sub.custom_kernel(data)
    finally: sub.cholesky_orthonormalize = ORIGINAL
    baseline_check = list(check_implementation(data, baseline)); del baseline
    if captured is None: raise RuntimeError("root not captured")
    stage = {
        "production": measure(lambda: ORIGINAL(captured, **kwargs_out)),
        "owned": measure(
            lambda: sub._e084_cholesky_orthonormalize256(captured, **kwargs_out)
        ),
    }
    production, production_fallback = call(data, False, True)
    candidate, candidate_fallback = call(data, True, True)
    actual = {
        "production_checker": list(check_implementation(data, production)),
        "candidate_checker": list(check_implementation(data, candidate)),
        "production_fallback": production_fallback,
        "candidate_fallback": candidate_fallback,
    }
    del production, candidate
    parent = None; rotations = []; decision = "NO_GO"
    safe = bool(
        actual["candidate_checker"][0]
        and candidate_fallback["rows"] <= production_fallback["rows"]
        and stage["production"]["median_ms"] - stage["owned"]["median_ms"] >= 0.35
    )
    if safe:
        parent = paired(data)
        safe = bool(
            parent["paired_saving_median_ms"] >= 0.35
            and parent["wins"] >= 18
            and max(parent["candidate_fallback_rows"], default=0)
            <= production_fallback["rows"]
        )
    if safe:
        for rotation in ROTATIONS:
            local = matrix_for(rotation)
            output, fallback = call(local, True, True)
            checker = list(check_implementation(local, output))
            row = {"rotation": rotation, "checker": checker, "fallback": fallback}
            row["passed"] = bool(checker[0] and fallback["rows"] == 0)
            rotations.append(row); safe &= row["passed"]
            del local, output
            if not safe: break
    if safe and len(rotations) == len(ROTATIONS): decision = "PROMOTE"
    result = {
        "experiment": "E1006b LAPACK root owned-n256 closure",
        "source_sha256": EXPECTED,
        "baseline_checker": baseline_check,
        "stage": stage,
        "actual": actual,
        "parent": parent,
        "rotations": rotations,
        "decision": decision,
        "source_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
