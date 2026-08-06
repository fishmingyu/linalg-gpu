"""E1569: GEMM-only polar replacements for the n768 root CQR checkpoint."""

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
OUTPUT = ROOT / "results/e1569_nearrank_root_polar_cqr.json"
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
DECLARED = 770005
ROTATIONS = (17, 5907, 99173, 20260703, 314159, 675891, 271828, 999,
             7, 11, 29, 73, 257, 4099, 65537, 8675309)
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_EIGH = torch.linalg.eigh
VARIANTS = (
    "system",
    "cqr_high",
    "polar1_high",
    "polar1_highest",
    "polar2_high",
    "polar_high_highest",
)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def polar(matrix: torch.Tensor, precisions: tuple[str, ...]) -> torch.Tensor:
    result = sub.normalize_columns_(matrix)
    previous = torch.get_float32_matmul_precision()
    try:
        for precision in precisions:
            torch.set_float32_matmul_precision(precision)
            gram = result.mT @ result
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            result = result @ gram
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


def root_orthogonalizer(variant: str):
    if variant == "cqr_high":
        return lambda matrix, **kwargs: sub.cholesky_orthonormalize(
            matrix,
            passes=int(kwargs.get("passes", 1)),
            ridge=float(kwargs.get("ridge", 1.0e-6)),
            final_ridge=float(kwargs.get("final_ridge", 1.0e-8)),
            inverse_precision=str(kwargs.get("inverse_precision", "highest")),
            gram_precision="high",
            check_cholesky_errors=False,
        )
    schedules = {
        "polar1_high": ("high",),
        "polar1_highest": ("highest",),
        "polar2_high": ("high", "high"),
        "polar_high_highest": ("high", "highest"),
    }
    return lambda matrix, **_kwargs: polar(matrix, schedules[variant])


@contextlib.contextmanager
def patched(variant: str, trace: list | None = None):
    def split(matrix, *args, **kwargs):
        if variant != "system" and matrix.shape[-1] == 768:
            kwargs = dict(kwargs)
            kwargs["orthogonalize_fn"] = root_orthogonalizer(variant)
        return ORIGINAL_SPLIT(matrix, *args, **kwargs)

    def eigh(matrix, *args, **kwargs):
        if trace is not None and matrix.ndim == 3 and matrix.shape[-1] == 1024:
            trace.append(list(matrix.shape))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    sub.spectral_split_fast_cholesky = split
    torch.linalg.eigh = eigh
    try:
        yield
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def call(data, variant, trace=None):
    with patched(variant, trace):
        return sub.custom_kernel(data)


@torch.no_grad()
def audit(data, variant):
    exact = []
    output = call(data, variant, exact)
    torch.cuda.synchronize()
    row = {
        "checker": list(check_implementation(data, output)),
        "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
        "exact1024_calls": exact,
    }
    del output
    return row


def elapsed(data, variant):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = call(data, variant)
    end.record(); end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(60, 1024, 0, benchmark_input_seed(DECLARED), "nearrank")
    rows = {}
    for variant in VARIANTS:
        audit_row = audit(data, variant)
        for _ in range(2):
            warm = call(data, variant); del warm
        torch.cuda.synchronize()
        samples = [elapsed(data, variant) for _ in range(9)]
        rows[variant] = {
            "audit": audit_row,
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        }
    baseline = rows["system"]["median_ms"]
    baseline_exact = rows["system"]["audit"]["exact1024_calls"]
    eligible = []
    for variant in VARIANTS[1:]:
        row = rows[variant]
        row["saving_ms"] = baseline - row["median_ms"]
        if (row["audit"]["checker"][0] and row["audit"]["finite"]
                and row["audit"]["exact1024_calls"] == baseline_exact
                and row["saving_ms"] >= 0.20):
            eligible.append(variant)
    best = max(eligible, key=lambda name: rows[name]["saving_ms"], default=None)
    result = {
        "experiment": "E1569 n768 root CQR polar replacement",
        "source_sha256": EXPECTED,
        "rows": rows,
        "best": best,
        "rotations": [],
    }
    if best:
        for rotation in ROTATIONS:
            seed = _combine(DECLARED, rotation)
            rotated = generate_input(60, 1024, 0, seed, "nearrank")
            production = audit(rotated, "system")
            candidate = audit(rotated, best)
            result["rotations"].append({
                "rotation": rotation,
                "seed": seed,
                "production": production,
                "candidate": candidate,
                "fallback_parity": production["exact1024_calls"] == candidate["exact1024_calls"],
            })
            del rotated
    result["promote"] = bool(
        best and len(result["rotations"]) == len(ROTATIONS)
        and all(row["candidate"]["checker"][0] and row["candidate"]["finite"]
                and row["fallback_parity"] for row in result["rotations"])
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
