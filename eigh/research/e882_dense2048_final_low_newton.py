"""E882: replace only dense2048's final low CQR by a polar Newton step.

Production performs root rank-1024 CQR at low iterations 4 and 8, then a
third CQR for the direct-complement high seed.  Earlier checkpoint audits
removed the second projector application together with its CQR; this script
keeps all eight range iterations and substitutes only call index one.
Research-only; submission.py is never edited.
"""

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
OUTPUT = ROOT / "results/e882_dense2048_final_low_newton_3d079df5.json"
EXPECTED = "3d079df5860a8c2c9da93643bea4b3d573b7350d506e51e4db5cd3e2e6c5b475"
DECLARED = 224466
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix(seed: int) -> torch.Tensor:
    return generate_input(8, 2048, 1, seed, "dense")


def polar_newton(value: torch.Tensor, steps: int, precision: str) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    result = value
    try:
        for _ in range(steps):
            gram = result.mT @ result
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            result = result @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    return result


@contextlib.contextmanager
def patched(variant: str, diagnostics: dict | None = None):
    root_calls = 0
    exact = {"calls": 0, "rows": 0}

    def cqr(value: torch.Tensor, **kwargs):
        nonlocal root_calls
        if value.shape[-2:] == (2048, 1024):
            index = root_calls
            root_calls += 1
            if index == 1 and variant != "production":
                if diagnostics is not None:
                    gram = value.mT @ value
                    identity = torch.eye(1024, device=value.device)
                    diagnostics["pre_scaled_fro_orth"] = float(
                        (gram - identity).norm() / 1024**0.5
                    )
                    diagnostics["pre_diag_min"] = float(gram.diagonal(dim1=-2, dim2=-1).min())
                    diagnostics["pre_diag_max"] = float(gram.diagonal(dim1=-2, dim2=-1).max())
                if variant == "normalize":
                    inverse = torch.rsqrt(
                        value.square().sum(dim=1, keepdim=True).clamp_min_(1.0e-40)
                    )
                    result = value * inverse
                elif variant == "newton_high":
                    result = polar_newton(value, 1, "high")
                elif variant == "newton_highest":
                    result = polar_newton(value, 1, "highest")
                elif variant == "newton2_high":
                    result = polar_newton(value, 2, "high")
                elif variant == "newton2_highest":
                    result = polar_newton(value, 2, "highest")
                else:
                    raise ValueError(variant)
                if diagnostics is not None:
                    gram = result.mT @ result
                    identity = torch.eye(1024, device=value.device)
                    diagnostics["post_scaled_fro_orth"] = float(
                        (gram - identity).norm() / 1024**0.5
                    )
                return result
        return ORIGINAL_CQR(value, **kwargs)

    def eigh(value: torch.Tensor, *args, **kwargs):
        if value.shape[-1] == 2048:
            exact["calls"] += 1
            exact["rows"] += value.shape[0]
        return ORIGINAL_EIGH(value, *args, **kwargs)

    sub.cholesky_orthonormalize = cqr
    torch.linalg.eigh = eigh
    try:
        yield exact
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        torch.linalg.eigh = ORIGINAL_EIGH


@torch.no_grad()
def call(data: torch.Tensor, variant: str, diagnostics: dict | None = None):
    with patched(variant, diagnostics) as exact:
        output = sub.custom_kernel(data)
    return output, dict(exact)


def elapsed(data: torch.Tensor, variant: str) -> tuple[float, dict]:
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, exact = call(data, variant)
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end)), exact


def paired(data: torch.Tensor, variant: str, pairs: int = 20) -> dict:
    for name in ("production", variant, variant, "production"):
        output, _ = call(data, name)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings, fallback_rows = [], []
    for pair in range(pairs):
        order = (("production", "production"), ("candidate", variant))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, name in order:
            clear_l2_cache()
            value, exact = elapsed(data, name)
            samples[label].append(value)
            local[label] = value
            if label == "candidate":
                fallback_rows.append(exact["rows"])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "candidate_fallback_rows": fallback_rows,
    }


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError("submission source drift")
    actual = matrix(benchmark_input_seed(DECLARED))
    variants = (
        "normalize",
        "newton_high",
        "newton_highest",
        "newton2_high",
        "newton2_highest",
    )
    result = {
        "experiment": "E882 dense2048 final-low-CQR Newton substitution",
        "source_sha256": EXPECTED,
        "screen": {},
        "timing": {},
        "rotations": {},
    }
    survivors = []
    for variant in variants:
        print("screen", variant, flush=True)
        diagnostics = {}
        output, exact = call(actual, variant, diagnostics)
        checked = list(check_implementation(actual, output))
        del output
        row = {"checker": checked, "exact_n2048": exact, "diagnostics": diagnostics}
        result["screen"][variant] = row
        if checked[0] and exact["rows"] == 0:
            survivors.append(variant)

    for variant in survivors:
        print("timing", variant, flush=True)
        result["timing"][variant] = paired(actual, variant)

    # Only candidates that save at least 0.5 ms at the parent earn rotations.
    promoted = [
        name for name in survivors
        if result["timing"][name]["paired_saving_median_ms"] >= 0.5
        and not any(result["timing"][name]["candidate_fallback_rows"])
    ]
    for variant in promoted:
        rows = []
        for rotation in ROTATIONS:
            seed = _combine(DECLARED, rotation)
            print("rotation", variant, rotation, flush=True)
            data = matrix(seed)
            output, exact = call(data, variant)
            rows.append({
                "rotation": rotation,
                "seed": seed,
                "checker": list(check_implementation(data, output)),
                "exact_n2048": exact,
            })
            del output, data
        result["rotations"][variant] = rows
    result["promoted"] = promoted
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
