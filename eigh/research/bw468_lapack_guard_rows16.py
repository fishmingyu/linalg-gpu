"""Audit halving LAPACK-even's continuous risk-repair row budget.

The fast range16 path currently repairs the riskiest 1/20 of a batch (32 of
640).  This research-only variant keeps the same rank-128 Rayleigh-Ritz repair,
certificate, and hard fallback, but caps the selected rows at 16.  It must
survive rotated batches and a paired parent gate before consideration.
"""

from __future__ import annotations

import contextlib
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
DECLARED_SEED = 780001
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL = sub._lapack_even_guarded_fast


def make_candidate():
    source = inspect.getsource(ORIGINAL)
    source = source.replace(
        "def _lapack_even_guarded_fast(",
        "def _bw468_lapack_even_guarded_rows16(",
        1,
    )
    old = "repair_rows = min(batch, max(16, (batch + 19) // 20))"
    new = "repair_rows = min(batch, 16)"
    if source.count(old) != 1:
        raise RuntimeError("LAPACK repair-row expression changed")
    source = source.replace(old, new, 1)
    namespace = dict(sub.__dict__)
    exec(source, namespace)
    return namespace["_bw468_lapack_even_guarded_rows16"]


CANDIDATE = make_candidate()


@contextlib.contextmanager
def patched():
    sub._lapack_even_guarded_fast = CANDIDATE
    try:
        yield
    finally:
        sub._lapack_even_guarded_fast = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


def elapsed(call):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = call()
    end.record()
    end.synchronize()
    duration = begin.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def paired(data: torch.Tensor, pairs: int = 32):
    for candidate in (False, True, True, False):
        output = parent(data, candidate)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "rows16": []}
    deltas = []
    for pair in range(pairs):
        arms = (("production", False), ("rows16", True))
        if pair & 1:
            arms = tuple(reversed(arms))
        local = {}
        for label, candidate in arms:
            local[label] = elapsed(
                lambda candidate=candidate: parent(data, candidate)
            )
            samples[label].append(local[label])
        deltas.append(local["rows16"] - local["production"])
    production = statistics.median(samples["production"])
    rows16 = statistics.median(samples["rows16"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "rows16_median_ms": rows16,
        "speedup": production / rows16,
        "saving_ms": production - rows16,
        "paired_delta_median_ms": statistics.median(deltas),
        "rows16_faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
        "paired_deltas_ms": deltas,
    }


@torch.no_grad()
def check(data: torch.Tensor):
    output = parent(data, True)
    good, message = check_implementation(data, output)
    return {"passed": bool(good), "message": message}


@torch.no_grad()
def main():
    actual = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(DECLARED_SEED),
        "lapack_dense_even_spectrum",
    )
    result = {
        "device": torch.cuda.get_device_name(),
        "actual_checker": check(actual),
        "parent_timing": paired(actual),
        "rotations": [],
        "submission_modified": False,
    }
    for global_seed in ROTATIONS:
        declared = _combine(DECLARED_SEED, global_seed)
        data = generate_input(
            640,
            512,
            0,
            benchmark_input_seed(declared),
            "lapack_dense_even_spectrum",
        )
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "checker": check(data),
        }
        result["rotations"].append(row)
        print("rotation", global_seed, row["checker"], flush=True)
    timing = result["parent_timing"]
    all_correct = result["actual_checker"]["passed"] and all(
        row["checker"]["passed"] for row in result["rotations"]
    )
    result["decision"] = (
        "promote for integration audit"
        if all_correct
        and timing["paired_delta_median_ms"] <= -0.15
        and timing["rows16_faster_pairs"] >= 24
        else "close: speed or rotated-tail gate failed"
    )
    path = ROOT / "results" / "bw468_lapack_guard_rows16.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
