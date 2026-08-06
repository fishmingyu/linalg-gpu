"""E883: current-source parent A/B for unchecked root Cholesky factorization."""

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
OUTPUT = ROOT / "results/e883_dense2048_cholesky_ex_3d079df5.json"
EXPECTED = "3d079df5860a8c2c9da93643bea4b3d573b7350d506e51e4db5cd3e2e6c5b475"
ORIGINAL = torch.linalg.cholesky
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


@contextlib.contextmanager
def patched(candidate: bool):
    calls = {"root": 0, "other": 0}

    def unchecked(value, *args, **kwargs):
        if value.shape[-1] == 1024:
            calls["root"] += 1
            return torch.linalg.cholesky_ex(
                value, upper=bool(kwargs.get("upper", False)), check_errors=False
            )[0]
        calls["other"] += 1
        return ORIGINAL(value, *args, **kwargs)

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
    return output, dict(calls)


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
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError("source drift")
    data = generate_input(8, 2048, 1, benchmark_input_seed(224466), "dense")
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
    result = {
        "experiment": "E883 unchecked cholesky_ex root A/B",
        "source_sha256": EXPECTED,
        "checker": checked,
        "candidate_calls": calls,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": len(savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "promote": bool(checked[0] and statistics.median(savings) >= 0.2),
        "rotations": [],
    }
    if result["promote"]:
        for rotation in ROTATIONS:
            seed = _combine(224466, rotation)
            rotated = generate_input(8, 2048, 1, seed, "dense")
            candidate_output, candidate_calls = call(rotated, True)
            result["rotations"].append({
                "rotation": rotation,
                "seed": seed,
                "checker": list(check_implementation(rotated, candidate_output)),
                "candidate_calls": candidate_calls,
                "finite": bool(
                    torch.isfinite(candidate_output[0]).all().item()
                    and torch.isfinite(candidate_output[1]).all().item()
                ),
            })
            del rotated, candidate_output
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
