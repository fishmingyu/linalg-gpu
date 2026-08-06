"""E951: route-local owned Jacobi for residual n16/n32 RR boundaries."""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
from functools import cache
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


EXPECTED_HASH = "cd7acfe3e4a924778ea94ffa7812fac6d10925b195c866a41db13487594f96ca"
OUTPUT = ROOT / "results/e951_route_local_n16_n32_jacobi_cd7acfe3.json"
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (
    None, 1, 2, 3, 17, 42, 123, 999, 1729, 5907,
    65537, 99173, 314159, 675891, 20260703, 8675309,
)
CASES = {
    "rankdef512": (640, 512, 0, "rankdef", 770003),
    "nearrank1024": (60, 1024, 0, "nearrank", 770005),
    "mixed512": (640, 512, 2, "mixed", 770001),
}


def build_n16_source() -> tuple[str, str]:
    name = "e951_n16_boundary_jacobi"
    source = (
        sub._N24_BOUNDARY_JACOBI_SOURCE
        .replace("__launch_bounds__(384, 1)", "__launch_bounds__(256, 1)")
        .replace("n24_boundary_jacobi", name)
        .replace("constexpr int N = 24;", "constexpr int N = 16;")
        .replace("constexpr int PITCH = 25;", "constexpr int PITCH = 17;")
        .replace("constexpr int NN = 576;", "constexpr int NN = 256;")
        .replace("linear += 384", "linear += 256")
        .replace("round_id < 23", "round_id < 15")
        .replace("? 23 :", "? 15 :")
        .replace("% 23", "% 15")
        .replace("+ 23", "+ 15")
        .replace("1.0e-5f * block_scale", "1.0e-6f * block_scale")
    )
    return source, name


@cache
def n16_kernel():
    source, name = build_n16_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def n16_eigh(matrix):
    vectors = torch.empty_like(matrix)
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    n16_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (matrix, vectors, values, matrix.shape[0]),
    )
    return vectors, values


def build_n32_source() -> tuple[str, str]:
    name = "e951_n32_boundary_jacobi_tight"
    source = (
        sub._N32_WARP_PAIR_SOURCE
        .replace("n32_warp_pair_jacobi", name)
        .replace("1.0e-4f * block_scale", "1.0e-5f * block_scale")
    )
    return source, name


@cache
def n32_kernel():
    source, name = build_n32_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def n32_eigh(matrix):
    vectors = torch.empty_like(matrix)
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    n32_kernel().launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, vectors, values, matrix.shape[0]),
    )
    return vectors, values


def matrix_for(case_name, rotation=None):
    batch, n, cond, kind, seed = CASES[case_name]
    declared = seed if rotation is None else _combine(seed, rotation)
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared), kind
    )


@contextmanager
def patched(enabled, capture=None):
    calls = []

    def wrapper(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        n = matrix.shape[-1]
        if enabled and n in (16, 32):
            if capture is not None:
                capture.setdefault(n, matrix.detach().clone())
            vectors, values = (
                n16_eigh(matrix) if n == 16 else n32_eigh(matrix)
            )
            return values, vectors
        if capture is not None and n in (16, 32):
            capture.setdefault(n, matrix.detach().clone())
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        yield calls
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH


@torch.no_grad()
def solve(data, enabled, capture=None):
    with patched(enabled, capture) as calls:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    return output, calls


@torch.no_grad()
def validate(data, enabled):
    output, calls = solve(data, enabled)
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "calls": calls,
        "large_fallbacks": [
            shape for shape in calls if shape[-1] == data.shape[-1]
        ],
    }


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=24):
    functions = {
        "baseline": lambda: solve(data, False)[0],
        "candidate": lambda: solve(data, True)[0],
    }
    for function in functions.values():
        function()
    names = tuple(functions)
    samples = {name: [] for name in names}
    savings = []
    for pair in range(pairs):
        order = names if not (pair & 1) else tuple(reversed(names))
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
def local_audit(matrix, solver):
    vectors, values = solver(matrix)
    symmetric = torch.tril(matrix) + torch.tril(matrix, diagonal=-1).mT
    return list(check_implementation(symmetric, (vectors, values)))


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    results = {}
    captured = {}
    for case_name in CASES:
        actual = matrix_for(case_name)
        local_capture = {}
        baseline_actual = validate(actual, False)
        solve(actual, True, local_capture)
        captured[case_name] = local_capture
        rows = []
        all_safe = True
        for rotation in ROTATIONS:
            data = actual if rotation is None else matrix_for(case_name, rotation)
            baseline = baseline_actual if rotation is None else validate(data, False)
            candidate = validate(data, True)
            safe = bool(
                candidate["checker"][0]
                and candidate["finite"]
                and candidate["large_fallbacks"] == baseline["large_fallbacks"]
            )
            rows.append(
                {"rotation": rotation, "safe": safe,
                 "baseline": baseline, "candidate": candidate}
            )
            all_safe &= safe
            print(case_name, rotation, safe, baseline, candidate, flush=True)
            if not safe:
                break
        timing = paired(actual) if all_safe else None
        results[case_name] = {
            "captured_shapes": {
                str(n): list(matrix.shape) for n, matrix in local_capture.items()
            },
            "local_audit": {
                "16": (
                    local_audit(local_capture[16], n16_eigh)
                    if 16 in local_capture else None
                ),
                "32": (
                    local_audit(local_capture[32], n32_eigh)
                    if 32 in local_capture else None
                ),
            },
            "rows": rows,
            "all_safe": all_safe,
            "parent_timing": timing,
            "decision": (
                "PROMOTE" if timing
                and timing["median_paired_saving_ms"] >= 0.10
                and timing["candidate_wins"] >= 20 else "NO_GO"
            ),
        }
    result = {
        "experiment": "E951 route-local n16/n32 owned Jacobi",
        "submission_sha256": digest,
        "cases": results,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
