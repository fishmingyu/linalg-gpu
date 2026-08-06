"""E924: one-probe fused Lanczos3 at dense2048's child and leaf levels.

The production route currently uses the generic two-probe framework DAG at
both n1024 and n512.  Dense cond-1 inputs have smooth spectra, so test whether
one deterministic Walsh probe is enough to choose the split center while a
single CTA performs all three matvec/reduction iterations.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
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


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"
OUTPUT = ROOT / "results/e924_dense2048_single_probe_fused_lanczos_fbf45750.json"
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)
ORIGINAL_STATS = sub.stochastic_lanczos_stats
NAME = "e924_n512_fused_lanczos3"


@functools.cache
def n512_kernel():
    source = (
        sub._E096_LANCZOS3_SOURCE.replace(sub._E096_LANCZOS3_NAME, NAME)
        .replace("constexpr int N = 352;", "constexpr int N = 512;")
        .replace("0.05330017908890261f", "0.04419417382415922f")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def n512_stats(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] != 512 or steps != 3:
        return ORIGINAL_STATS(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    n512_kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (matrix, median, lower, upper, dense_flags),
    )
    return median, lower, upper


def candidate_stats(mode: str):
    @torch.no_grad()
    def stats(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
        n = matrix.shape[-1]
        if mode in ("child", "both") and n == 1024 and steps == 3:
            return sub._e189_fused_n1024_lanczos3(
                matrix, steps=steps, probes=1
            )
        if mode in ("leaf", "both") and n == 512 and steps == 3:
            return n512_stats(matrix, steps=steps, probes=1)
        return ORIGINAL_STATS(matrix, steps=steps, probes=probes)

    return stats


@contextmanager
def patched(mode: str):
    sub.stochastic_lanczos_stats = (
        ORIGINAL_STATS if mode == "baseline" else candidate_stats(mode)
    )
    try:
        yield
    finally:
        sub.stochastic_lanczos_stats = ORIGINAL_STATS


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def solve(data: torch.Tensor, mode: str):
    with patched(mode):
        return sub.custom_kernel(data)


@torch.no_grad()
def validate(data: torch.Tensor, mode: str) -> dict:
    original = torch.linalg.eigh
    calls = []

    def wrapper(matrix, *args, **kwargs):
        if matrix.shape[-1] >= 2048:
            calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        output = solve(data, mode)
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


def paired(data: torch.Tensor, mode: str, pairs: int = 20) -> dict:
    old = lambda: solve(data, "baseline")
    new = lambda: solve(data, mode)
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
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
    actual = matrix_for()
    baseline = validate(actual, "baseline")
    modes = {}
    promising = []
    for mode in ("child", "leaf", "both"):
        candidate = validate(actual, mode)
        safe = bool(
            candidate["checker"][0]
            and candidate["finite"]
            and candidate["fallbacks"] == baseline["fallbacks"]
        )
        timing = paired(actual, mode) if safe else None
        modes[mode] = {
            "actual_safe": safe,
            "actual": candidate,
            "timing": timing,
        }
        if timing is not None and timing["paired_saving_median_ms"] >= 0.15:
            promising.append(mode)
        print(mode, safe, timing, flush=True)

    rotations = {}
    for mode in promising:
        rows = []
        all_safe = True
        for rotation in ROTATIONS[1:]:
            data = matrix_for(rotation)
            old = validate(data, "baseline")
            new = validate(data, mode)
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
            print(mode, rotation, safe, new, flush=True)
            if not safe:
                break
        rotations[mode] = {"all_safe": all_safe, "rows": rows}

    result = {
        "experiment": "E924 dense2048 single-probe fused Lanczos3",
        "submission_sha256": digest,
        "baseline_actual": baseline,
        "modes": modes,
        "promising": promising,
        "rotations": rotations,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
