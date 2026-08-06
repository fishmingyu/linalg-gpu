"""E941: replace dense1024's child Lanczos5 estimator with fused Lanczos3.

This is a mathematical gate before writing any new kernel.  The production
child estimator performs five matrix-vector recurrences and then crosses back
into PyTorch for a batched 5x5 EVD and weighted median.  E924 already provides
an analytic, fully fused three-step estimator at n512.  Patch only that child
callback, validate rotated benchmark inputs, and promote only if the complete
parent improves consistently without adding an exact n1024 fallback.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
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


EXPECTED_HASH = "9f91a3eec35a3d3a07cd9a49519e312fe85a3d9caf448b3be291141599ff78a7"
OUTPUT = ROOT / "results/e941_dense1024_child_lanczos3_gate_9f91a3ee.json"
ROTATIONS = (
    None,
    1,
    2,
    3,
    17,
    42,
    123,
    999,
    1729,
    5907,
    65537,
    99173,
    314159,
    675891,
    20260703,
    8675309,
)
ORIGINAL = sub._e192_fused_n512_lanczos5


@torch.no_grad()
def candidate(matrix: torch.Tensor, *, steps: int = 5, probes: int = 1):
    if matrix.shape[-1] != 512 or steps != 5:
        return ORIGINAL(matrix, steps=steps, probes=probes)
    return sub._e924_fused_n512_lanczos3(matrix, steps=3, probes=probes)


@contextmanager
def patched(enabled: bool):
    sub._e192_fused_n512_lanczos5 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e192_fused_n512_lanczos5 = ORIGINAL


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def solve(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def validate(data: torch.Tensor, enabled: bool) -> dict:
    original_eigh = torch.linalg.eigh
    large_fallbacks: list[list[int]] = []

    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] >= 1024:
            large_fallbacks.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        output = solve(data, enabled)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "large_fallbacks": large_fallbacks,
    }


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


def paired(data: torch.Tensor, pairs: int = 24) -> dict:
    functions = {
        "baseline": lambda: solve(data, False),
        "candidate": lambda: solve(data, True),
    }
    functions["baseline"]()
    functions["candidate"]()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for index in range(pairs):
        order = ("baseline", "candidate")
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["baseline"] - row["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")

    rows = []
    actual = None
    all_safe = True
    for rotation in ROTATIONS:
        data = matrix_for(rotation)
        if rotation is None:
            actual = data
        baseline = validate(data, False)
        trial = validate(data, True)
        safe = bool(
            trial["checker"][0]
            and trial["finite"]
            and trial["large_fallbacks"] == baseline["large_fallbacks"]
        )
        rows.append(
            {
                "rotation": rotation,
                "safe": safe,
                "baseline": baseline,
                "candidate": trial,
            }
        )
        all_safe &= safe
        print(rotation, safe, baseline, trial, flush=True)
        if not safe:
            break

    timing = paired(actual) if all_safe else None
    promote = bool(
        timing
        and timing["median_paired_saving_ms"] >= 0.10
        and timing["candidate_wins"] >= 20
    )
    result = {
        "experiment": "E941 dense1024 child fused Lanczos3 math gate",
        "submission_sha256": digest,
        "rows": rows,
        "all_safe": all_safe,
        "timing": timing,
        "decision": "PROMOTE" if promote else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
