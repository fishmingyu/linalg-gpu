"""E887: screen remaining scored routes for synchronous Cholesky-check tax."""

from __future__ import annotations

import contextlib
import hashlib
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e887_unchecked_cholesky_route_sweep_c2a2cdf3.json"
EXPECTED = "c2a2cdf3822a372b0a3fcbf5565ae0314768d371eea03f1ce195ee1913548896"
ORIGINAL = torch.linalg.cholesky
SPECS = (
    ("dense512", 640, 512, 2, 1029, "dense"),
    ("mixed512", 640, 512, 2, 770001, "mixed"),
    ("rankdef512", 640, 512, 0, 770003, "rankdef"),
    ("clustered512", 640, 512, 0, 770004, "clustered"),
    ("lapack512", 640, 512, 0, 780001, "lapack_dense_even_spectrum"),
    ("dense1024", 60, 1024, 2, 75342, "dense"),
    ("mixed1024", 60, 1024, 2, 770002, "mixed"),
    ("geometric1024", 60, 1024, 0, 780007, "lapack_dense_geometric_spectrum"),
)


@contextlib.contextmanager
def patched(candidate: bool):
    calls = []

    def unchecked(value, *args, **kwargs):
        calls.append(list(value.shape))
        return torch.linalg.cholesky_ex(
            value, upper=bool(kwargs.get("upper", False)), check_errors=False
        )[0]

    if candidate:
        torch.linalg.cholesky = unchecked
    try:
        yield calls
    finally:
        torch.linalg.cholesky = ORIGINAL


@torch.no_grad()
def call(data, candidate):
    with patched(candidate) as calls:
        output = sub.custom_kernel(data)
    return output, list(calls)


def elapsed(data, candidate):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, calls = call(data, candidate)
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end)), calls


@torch.no_grad()
def main():
    if hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest() != EXPECTED:
        raise RuntimeError("source drift")
    result = {
        "experiment": "E887 unchecked Cholesky scored-route sweep",
        "source_sha256": EXPECTED,
        "routes": {},
    }
    for name, batch, n, cond, declared, case in SPECS:
        print("route", name, flush=True)
        data = generate_input(
            batch, n, cond, benchmark_input_seed(declared), case
        )
        output, calls = call(data, True)
        checked = list(check_implementation(data, output))
        del output
        if not calls:
            result["routes"][name] = {
                "calls": [], "checker": checked, "decision": "no system cholesky"
            }
            continue
        for candidate in (False, True, True, False):
            output, _ = call(data, candidate)
            del output
        torch.cuda.synchronize()
        samples = {"production": [], "candidate": []}
        savings = []
        for pair in range(12):
            order = (("production", False), ("candidate", True))
            if pair & 1:
                order = tuple(reversed(order))
            local = {}
            for label, candidate in order:
                clear_l2_cache()
                value, _ = elapsed(data, candidate)
                samples[label].append(value)
                local[label] = value
            savings.append(local["production"] - local["candidate"])
        result["routes"][name] = {
            "calls": calls,
            "checker": checked,
            "production_median_ms": statistics.median(samples["production"]),
            "candidate_median_ms": statistics.median(samples["candidate"]),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "pairs": len(savings),
            "samples_ms": samples,
            "paired_savings_ms": savings,
            "screen_promising": bool(
                checked[0] and statistics.median(savings) >= 0.2
            ),
        }
        del data
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
