"""E925: reduce the promoted n512 leaf endpoint probe from 3 to 2 steps."""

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


EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
OUTPUT = ROOT / "results/e925_dense2048_leaf_lanczos2_801985b8.json"
ROTATIONS = (None, 17, 5907, 99173, 20260703, 314159, 675891)
ORIGINAL = sub._e924_fused_n512_lanczos3
NAME = "e925_n512_fused_lanczos2"


@functools.cache
def kernel():
    source = (
        sub._E096_LANCZOS3_SOURCE.replace(sub._E096_LANCZOS3_NAME, NAME)
        .replace("constexpr int N = 352;", "constexpr int N = 512;")
        .replace("0.05330017908890261f", "0.04419417382415922f")
        .replace("__shared__ float diagonal[3];", "__shared__ float diagonal[2];")
        .replace("__shared__ float off[2];", "__shared__ float off[1];")
        .replace("step < 3", "step < 2")
        .replace("step < 2 && tid == 0", "step < 1 && tid == 0")
    )
    analytic = source.index(
        "  if (tid == 0) {\n    const float a = diagonal[0];"
    )
    source = source[:analytic] + """
  if (tid == 0) {
    const float a = diagonal[0];
    const float d = diagonal[1];
    const float b = off[0];
    const float q = 0.5f * (a + d);
    const float radius = sqrtf(fmaxf(
        0.25f * (a - d) * (a - d) + b * b, 1.0e-30f));
    lower[batch] = q - radius;
    upper[batch] = q + radius;
    median[batch] = q;
  }
}
"""
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def lanczos2(matrix: torch.Tensor, *, steps: int = 3, probes: int = 2):
    if matrix.shape[-1] != 512 or steps != 3:
        return ORIGINAL(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    dense_flags = torch.empty((batch,), device=matrix.device, dtype=torch.bool)
    kernel().launch(
        (batch, 1, 1),
        (512, 1, 1),
        (matrix, median, lower, upper, dense_flags),
    )
    return median, lower, upper


@contextmanager
def patched(candidate: bool):
    sub._e924_fused_n512_lanczos3 = lanczos2 if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e924_fused_n512_lanczos3 = ORIGINAL


def matrix_for(rotation: int | None = None):
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def solve(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def validate(data, candidate):
    original = torch.linalg.eigh
    calls = []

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
        "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
        "fallbacks": calls,
    }


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, pairs=24):
    old = lambda: solve(data, False)
    new = lambda: solve(data, True)
    old(); new(); new(); old(); torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        baseline.append(row[False]); candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "baseline_median_ms": statistics.median(baseline),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(x > 0 for x in savings),
        "pairs": pairs,
        "baseline_samples_ms": baseline,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


def main():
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
        safe = bool(new["checker"][0] and new["finite"] and new["fallbacks"] == old["fallbacks"])
        rows.append({"rotation": rotation, "safe": safe, "baseline": old, "candidate": new})
        all_safe &= safe
        print(rotation, safe, old, new, flush=True)
        if not safe:
            break
    timing = paired(actual) if all_safe else None
    result = {
        "experiment": "E925 dense2048 n512 leaf fused Lanczos2",
        "submission_sha256": digest,
        "rows": rows,
        "all_safe": all_safe,
        "timing": timing,
        "decision": (
            "PROMOTE" if timing and timing["paired_saving_median_ms"] >= 0.15
            and timing["wins"] >= 18 else "NO_GO"
        ),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
