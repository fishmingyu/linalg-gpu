"""E885: unchecked system Cholesky on the certified nearrank1024 route."""

from __future__ import annotations

import contextlib
import hashlib
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e885_nearrank_cholesky_ex_9be857ee.json"
EXPECTED = "9be857eed6a64f9704bea28b8fd2b5cca5dce6eb0c4942ccdea2178c611fc75a"
DECLARED = 770005
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
ORIGINAL = torch.linalg.cholesky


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
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(DECLARED), "nearrank"
    )
    output, calls = call(data, True)
    checked = list(check_implementation(data, output))
    del output
    for candidate in (False, True, True, False) * 2:
        output, _ = call(data, candidate)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(24):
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
    saving = statistics.median(savings)
    result = {
        "experiment": "E885 nearrank unchecked cholesky_ex A/B",
        "source_sha256": EXPECTED,
        "checker": checked,
        "candidate_calls": calls,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": saving,
        "wins": sum(value > 0 for value in savings),
        "pairs": len(savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "rotations": [],
    }
    if checked[0] and saving >= 0.2:
        for rotation in ROTATIONS:
            seed = _combine(DECLARED, rotation)
            rotated = generate_input(60, 1024, 0, seed, "nearrank")
            candidate_output, candidate_calls = call(rotated, True)
            result["rotations"].append({
                "rotation": rotation,
                "seed": seed,
                "checker": list(check_implementation(rotated, candidate_output)),
                "calls": candidate_calls,
                "finite": bool(
                    torch.isfinite(candidate_output[0]).all().item()
                    and torch.isfinite(candidate_output[1]).all().item()
                ),
            })
            del rotated, candidate_output
    result["promote"] = bool(
        checked[0]
        and saving >= 0.2
        and len(result["rotations"]) == len(ROTATIONS)
        and all(row["checker"][0] and row["finite"] for row in result["rotations"])
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
