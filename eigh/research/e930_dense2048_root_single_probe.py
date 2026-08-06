"""E930: test one Lanczos probe only at the dense2048 root split.

This is deliberately a mathematical gate.  It keeps the generic PyTorch
implementation so that a failed split is cheap to reject before writing a
specialized fused n2048 kernel.  The already-promoted n512 E924 leaf probe is
unchanged, and the n1024 child split retains its required two probes.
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


EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
OUTPUT = ROOT / "results/e930_dense2048_root_single_probe_801985b8.json"
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)
ORIGINAL_STATS = sub.stochastic_lanczos_stats


@torch.no_grad()
def candidate_stats(
    matrix: torch.Tensor, *, steps: int = 32, probes: int = 8
):
    if matrix.shape[-1] == 2048 and steps == 3 and probes == 2:
        return ORIGINAL_STATS(matrix, steps=steps, probes=1)
    return ORIGINAL_STATS(matrix, steps=steps, probes=probes)


@contextmanager
def patched(candidate: bool):
    sub.stochastic_lanczos_stats = candidate_stats if candidate else ORIGINAL_STATS
    try:
        yield
    finally:
        sub.stochastic_lanczos_stats = ORIGINAL_STATS


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def solve(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def validate(data: torch.Tensor, candidate: bool) -> dict:
    original = torch.linalg.eigh
    calls: list[list[int]] = []

    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] >= 2048:
            calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        output = solve(data, candidate)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "fallbacks": calls,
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
    old = lambda: solve(data, False)
    new = lambda: solve(data, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline: list[float] = []
    candidate: list[float] = []
    savings: list[float] = []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        baseline.append(row[False])
        candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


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
        old = validate(data, False)
        new = validate(data, True)
        safe = bool(
            new["checker"][0]
            and new["finite"]
            and new["fallbacks"] == old["fallbacks"]
        )
        rows.append(
            {
                "rotation": rotation,
                "safe": safe,
                "baseline": old,
                "candidate": new,
            }
        )
        all_safe &= safe
        print(rotation, safe, old, new, flush=True)
        if not safe:
            break

    timing = paired(actual) if all_safe else None
    result = {
        "experiment": "E930 dense2048 root single-probe Lanczos3 math gate",
        "submission_sha256": digest,
        "rows": rows,
        "all_safe": all_safe,
        "timing": timing,
        "decision": (
            "WRITE_FUSED_KERNEL"
            if timing
            and timing["paired_saving_median_ms"] >= 0.15
            and timing["wins"] >= 18
            else "NO_GO"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
