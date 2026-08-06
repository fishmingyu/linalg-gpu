"""E1568: replace the sole n768 root range CQR by column normalization.

The n384 child split keeps all five CQR checkpoints.  This is expressed by
the mathematical stage (split dimension), not by a call counter.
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
SOURCE = ROOT / "submission.py"
OUTPUT = ROOT / "results/e1568_nearrank_root_cqr_skip.json"
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
DECLARED = 770005
ROTATIONS = (
    17, 5907, 99173, 20260703, 314159, 675891, 271828, 999,
    7, 11, 29, 73, 257, 4099, 65537, 8675309,
)
ORIGINAL_SPLIT = sub.spectral_split_fast_cholesky
ORIGINAL_EIGH = torch.linalg.eigh


def digest() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


@torch.no_grad()
def normalize_only(matrix: torch.Tensor, **_kwargs) -> torch.Tensor:
    return sub.normalize_columns_(matrix)


@contextlib.contextmanager
def patched(candidate: bool, trace_exact: list | None = None):
    def split(matrix, *args, **kwargs):
        if candidate and matrix.shape[-1] == 768:
            kwargs = dict(kwargs)
            kwargs["orthogonalize_fn"] = normalize_only
        return ORIGINAL_SPLIT(matrix, *args, **kwargs)

    def eigh(matrix, *args, **kwargs):
        if trace_exact is not None and matrix.ndim == 3 and matrix.shape[-1] == 1024:
            trace_exact.append(list(matrix.shape))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    sub.spectral_split_fast_cholesky = split
    torch.linalg.eigh = eigh
    try:
        yield
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
        sub.spectral_split_fast_cholesky = ORIGINAL_SPLIT


@torch.no_grad()
def call(data: torch.Tensor, candidate: bool, trace_exact: list | None = None):
    with patched(candidate, trace_exact):
        return sub.custom_kernel(data)


def elapsed(data: torch.Tensor, candidate: bool) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = call(data, candidate)
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


@torch.no_grad()
def audit(data: torch.Tensor, candidate: bool) -> dict:
    exact = []
    output = call(data, candidate, exact)
    torch.cuda.synchronize()
    result = {
        "checker": list(check_implementation(data, output)),
        "finite": bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()),
        "exact1024_calls": exact,
    }
    del output
    return result


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(60, 1024, 0, benchmark_input_seed(DECLARED), "nearrank")
    production_audit = audit(data, False)
    candidate_audit = audit(data, True)
    for candidate in (False, True, True, False):
        warm = call(data, candidate)
        del warm
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(32):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            label = "candidate" if candidate else "production"
            local[label] = elapsed(data, candidate)
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    result = {
        "experiment": "E1568 nearrank n768 root normalize-only checkpoint",
        "source_sha256": EXPECTED,
        "production_audit": production_audit,
        "candidate_audit": candidate_audit,
        "timing": {
            "production_median_ms": statistics.median(samples["production"]),
            "candidate_median_ms": statistics.median(samples["candidate"]),
            "paired_saving_median_ms": statistics.median(savings),
            "candidate_wins": sum(value > 0 for value in savings),
            "pairs": len(savings),
            "samples_ms": samples,
            "paired_savings_ms": savings,
        },
        "rotations": [],
    }
    if (
        candidate_audit["checker"][0]
        and candidate_audit["exact1024_calls"] == production_audit["exact1024_calls"]
        and result["timing"]["paired_saving_median_ms"] >= 0.25
    ):
        for rotation in ROTATIONS:
            seed = _combine(DECLARED, rotation)
            rotated = generate_input(60, 1024, 0, seed, "nearrank")
            production = audit(rotated, False)
            candidate = audit(rotated, True)
            result["rotations"].append({
                "rotation": rotation,
                "seed": seed,
                "production": production,
                "candidate": candidate,
                "fallback_parity": (
                    production["exact1024_calls"] == candidate["exact1024_calls"]
                ),
            })
            del rotated
    result["promote"] = bool(
        len(result["rotations"]) == len(ROTATIONS)
        and all(
            row["candidate"]["checker"][0]
            and row["candidate"]["finite"]
            and row["fallback_parity"]
            for row in result["rotations"]
        )
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
