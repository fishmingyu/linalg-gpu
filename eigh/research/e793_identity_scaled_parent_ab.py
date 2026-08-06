"""Paired audit of the shared fused ``I - A / scale`` helper."""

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


EXPECTED_HASH = "d6d307c21ae118eb224bfbc3bb2c18e0fe65bfc4d2b599a2b2628e2efc77becf"
OUTPUT = ROOT / "results/e793_identity_scaled_parent_ab.json"
FUSED = sub._identity_minus_scaled
CASES = {
    "n352": (40, 352, 1, 123456, "dense"),
    "rankdef512": (640, 512, 0, 770003, "rankdef"),
    "dense2048": (8, 2048, 1, 224466, "dense"),
}


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def old_identity_minus_scaled(matrix, scale):
    batch, n, _ = matrix.shape
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    return eye - matrix / scale[:, None, None]


@contextlib.contextmanager
def patched(candidate: bool):
    sub._identity_minus_scaled = FUSED if candidate else old_identity_minus_scaled
    try:
        yield
    finally:
        sub._identity_minus_scaled = FUSED


@torch.no_grad()
def call(data, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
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


def paired(old, new, pairs: int = 16) -> dict:
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        production.append(row[False])
        candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(production),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "production_samples_ms": production,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    if int(torch.cuda.current_stream().cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("default stream required")
    result = {
        "experiment": "E793 fused identity-minus-scaled parent A/B",
        "submission_sha256": EXPECTED_HASH,
        "rows": {},
    }
    for name, (batch, n, cond, seed, case) in CASES.items():
        data = generate_input(batch, n, cond, benchmark_input_seed(seed), case)
        old_output = call(data, False)
        new_output = call(data, True)
        timing = paired(lambda: call(data, False), lambda: call(data, True))
        result["rows"][name] = {
            "production_checker": list(check_implementation(data, old_output)),
            "candidate_checker": list(check_implementation(data, new_output)),
            "vectors_bitwise": bool(torch.equal(old_output[0], new_output[0])),
            "values_bitwise": bool(torch.equal(old_output[1], new_output[1])),
            "timing": timing,
        }
        print(name, json.dumps(timing, sort_keys=True), flush=True)
    result["decision"] = "MEASURED"
    result["submission_sha256_at_finish"] = source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], flush=True)


if __name__ == "__main__":
    main()
