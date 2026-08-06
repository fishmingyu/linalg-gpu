"""E1573: mixed512 spectrum final-CQR replacement schedules."""

from __future__ import annotations

import contextlib
import hashlib
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research.e1544_mixed512_lowrank_residual_scores import mixed


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1573_spectrum_final_cqr_schedules.json"
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
ORIGINAL_PRE = sub._e484_mixed_spectrum_pre
ORIGINAL_CQR = sub._e084_cholesky_orthonormalize256
VARIANTS = ("high2", "high3", "high4", "high_norm", "high2_norm", "highest1")
ROTATIONS = (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828,
             314159, 999, 42, 123, 1729, 65537, 675891, 8675309)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def newton(matrix, precision):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        gram = matrix.mT @ matrix
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return matrix @ gram
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def replacement(matrix, variant):
    if variant == "highest1":
        return newton(matrix, "highest")
    result = newton(matrix, "high")
    extra_steps = {"high2": 1, "high3": 2, "high4": 3, "high2_norm": 1}.get(variant, 0)
    for _ in range(extra_steps):
        result = newton(result, "high")
    if variant in ("high_norm", "high2_norm"):
        result = sub.normalize_columns_(result)
    return result


@torch.no_grad()
def candidate_pre(data, variant):
    state = {"count": 0}

    def cqr(matrix, *args, **kwargs):
        index = state["count"]
        state["count"] += 1
        if index == 1:
            return replacement(matrix, variant)
        return ORIGINAL_CQR(matrix, *args, **kwargs)

    sub._e084_cholesky_orthonormalize256 = cqr
    try:
        output = ORIGINAL_PRE(data)
        if state["count"] != 2:
            raise RuntimeError(state)
        return output
    finally:
        sub._e084_cholesky_orthonormalize256 = ORIGINAL_CQR


@contextlib.contextmanager
def patched(variant):
    sub._e484_mixed_spectrum_pre = (
        ORIGINAL_PRE if variant is None else lambda data: candidate_pre(data, variant)
    )
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE


@torch.no_grad()
def parent(data, variant, exact=None):
    original_eigh = torch.linalg.eigh
    if exact is not None:
        def tracked(matrix, *args, **kwargs):
            if matrix.ndim == 3 and matrix.shape[-1] == 512:
                exact.append(list(matrix.shape))
            return original_eigh(matrix, *args, **kwargs)
        torch.linalg.eigh = tracked
    try:
        with patched(variant):
            return sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh


def elapsed(data, variant):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = parent(data, variant); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, variant, pairs=48):
    for selected in (None, variant, variant, None):
        output = parent(data, selected); del output
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (None, variant) if index % 2 == 0 else (variant, None)
        local = {}
        for selected in order:
            label = "production" if selected is None else "candidate"
            local[label] = elapsed(data, selected)
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    public = mixed()
    result = {
        "experiment": "E1573 spectrum final CQR replacement schedules",
        "source_sha256": EXPECTED,
        "variants": {},
    }
    for variant in VARIANTS:
        audits = []
        for rotation in ROTATIONS:
            data = public if rotation is None else mixed(rotation)
            production_exact, candidate_exact = [], []
            production = parent(data, None, production_exact)
            candidate = parent(data, variant, candidate_exact)
            row = {
                "rotation": rotation,
                "production_checker": list(check_implementation(data, production)),
                "candidate_checker": list(check_implementation(data, candidate)),
                "production_exact": production_exact,
                "candidate_exact": candidate_exact,
            }
            audits.append(row)
            del production, candidate
            if not row["candidate_checker"][0] or production_exact != candidate_exact:
                break
        safe = len(audits) == len(ROTATIONS) and all(
            row["candidate_checker"][0]
            and row["production_exact"] == row["candidate_exact"]
            for row in audits
        )
        public_safe = (
            audits[0]["candidate_checker"][0]
            and audits[0]["production_exact"] == audits[0]["candidate_exact"]
        )
        result["variants"][variant] = {
            "audits": audits,
            "broad_safe": safe,
            "timing": paired(public, variant) if public_safe else None,
        }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
