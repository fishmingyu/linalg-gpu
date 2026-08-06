"""Paired parent audit of the shared E787 fused shift/scale candidate."""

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


EXPECTED_HASH = "b0cfa54727d795276d460979fc10831636240f64c75b14d502d8e031921feb18"
OUTPUT = ROOT / "results/e805_safe_shift_parent_ab.json"
FUSED = sub._shift_scale_symmetric
CASES = {
    "dense1024": (60, 1024, 2, 75342, "dense"),
    "dense2048": (8, 2048, 1, 224466, "dense"),
    "nearrank1024": (60, 1024, 0, 770005, "nearrank"),
}


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def old_shift_scale(matrix, center, radius):
    batch, n, _ = matrix.shape
    eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)
    return (
        matrix - center[:, None, None] * eye
    ) / radius[:, None, None]


@contextlib.contextmanager
def patched(candidate: bool):
    sub._shift_scale_symmetric = FUSED if candidate else old_shift_scale
    try:
        yield
    finally:
        sub._shift_scale_symmetric = FUSED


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
    production = []
    candidate = []
    savings = []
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
        "experiment": "E805 bitwise-safe shift/scale parent A/B",
        "submission_sha256": EXPECTED_HASH,
        "rows": {},
    }
    for name, (batch, n, cond, seed, case) in CASES.items():
        data = generate_input(
            batch, n, cond, benchmark_input_seed(seed), case
        )
        old_output = call(data, False)
        new_output = call(data, True)
        row = {
            "production_checker": list(check_implementation(data, old_output)),
            "candidate_checker": list(check_implementation(data, new_output)),
            "vectors_bitwise": bool(torch.equal(old_output[0], new_output[0])),
            "values_bitwise": bool(torch.equal(old_output[1], new_output[1])),
            "timing": paired(
                lambda: call(data, False),
                lambda: call(data, True),
            ),
        }
        result["rows"][name] = row
        print(name, json.dumps(row["timing"], sort_keys=True), flush=True)
    result["minimum_required_saving_ms"] = 0.15
    result["decision"] = (
        "ADVANCE_VALIDATION"
        if all(
            row["candidate_checker"][0]
            and row["timing"]["paired_saving_median_ms"] >= 0.15
            for row in result["rows"].values()
        )
        else "NO_GO_PARENT_GATE"
    )
    result["submission_sha256_at_finish"] = source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(result["decision"], flush=True)


if __name__ == "__main__":
    main()
