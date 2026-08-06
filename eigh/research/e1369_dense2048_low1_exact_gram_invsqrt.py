"""E1369: rescue dense2048 root-low1 inverse root with an accurate Gram.

The established five-step polynomial is unchanged.  This experiment isolates
Gram precision from recurrence precision at the second root rank-1024
checkpoint on current E1344.
"""

from __future__ import annotations

from contextlib import contextmanager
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


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1369_dense2048_low1_exact_gram_invsqrt.json"
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh
ALPHA_SCALE = 3.6
INITIAL_SQUARE = 1.49822055
COEFFICIENTS = (5.84849630, 0.08566729, 0.99543687, 0.34096776, 0.37504056)


@torch.no_grad()
def inverse_root(value, gram_precision, recurrence_precision):
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision(gram_precision)
        gram = value.mT @ value
        batch, rank, _ = gram.shape
        identity = torch.eye(rank, device=value.device).expand(batch, -1, -1)
        alpha = ALPHA_SCALE * gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        operator = gram / alpha[:, :, None]
        inverse = identity * INITIAL_SQUARE**0.5
        torch.set_float32_matmul_precision(recurrence_precision)
        for coefficient in COEFFICIENTS:
            inner = operator @ inverse
            error = torch.baddbmm(
                identity, inverse, inner, beta=1.0, alpha=-1.0
            )
            factor = torch.baddbmm(
                error, error, error, beta=0.5, alpha=coefficient
            )
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            product = inverse @ factor
            inverse = torch.lerp(product, product.mT, 0.5)
        inverse /= alpha.sqrt()[:, :, None]
        return value @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, pairs):
    base(); candidate(); torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(function) for name, function in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


def capture(data):
    calls = []
    def wrapper(value, **kwargs):
        if value.shape[-2:] == (2048, 1024):
            calls.append((value.detach().clone(), dict(kwargs)))
        return ORIGINAL_CQR(value, **kwargs)
    sub.cholesky_orthonormalize = wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
    if len(calls) != 2:
        raise RuntimeError(f"expected two root-low calls, got {len(calls)}")
    return output, calls[1]


@contextmanager
def patched(variant):
    root_call = 0
    gram_precision, recurrence_precision = variant
    def wrapper(value, **kwargs):
        nonlocal root_call
        if value.shape[-2:] == (2048, 1024):
            index = root_call
            root_call += 1
            if index == 1:
                return inverse_root(value, gram_precision, recurrence_precision)
        return ORIGINAL_CQR(value, **kwargs)
    sub.cholesky_orthonormalize = wrapper
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR


def parent(data, variant):
    exact = {"calls": 0, "rows": 0}
    def traced_eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-1] == 2048:
            exact["calls"] += 1
            exact["rows"] += value.shape[0]
        return ORIGINAL_EIGH(value, *args, **kwargs)
    torch.linalg.eigh = traced_eigh
    try:
        if variant is None:
            output = sub.custom_kernel(data)
        else:
            with patched(variant):
                output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(8, 2048, 1, benchmark_input_seed(224466), "dense")
    baseline_parent, (checkpoint, kwargs) = capture(data)
    production = ORIGINAL_CQR(checkpoint, **kwargs)
    identity = torch.eye(1024, device=checkpoint.device).expand(8, -1, -1)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    production_orth = production.mT @ production - identity
    torch.set_float32_matmul_precision(previous)
    variants = []
    for variant in (("high", "highest"), ("highest", "high"), ("highest", "highest")):
        candidate = inverse_root(checkpoint, *variant)
        old = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        error = candidate.mT @ candidate - identity
        torch.set_float32_matmul_precision(old)
        quality = {
            "finite": bool(torch.isfinite(candidate).all().item()),
            "orth_scaled_fro_max": float((error.norm(dim=(-2, -1)) / 1024**0.5).max()),
            "orth_max_abs": float(error.abs().amax()),
            "production_scaled_fro_max": float((production_orth.norm(dim=(-2, -1)) / 1024**0.5).max()),
        }
        stage = paired(
            lambda: ORIGINAL_CQR(checkpoint, **kwargs),
            lambda v=variant: inverse_root(checkpoint, *v),
            12,
        )
        if quality["finite"] and quality["orth_scaled_fro_max"] <= 0.003 and stage["paired_saving_median_ms"] >= 0.15:
            trial, exact = parent(data, variant)
            checker = list(check_implementation(data, trial))
            parent_timing = paired(
                lambda: parent(data, None)[0],
                lambda v=variant: parent(data, v)[0],
                16,
            ) if checker[0] and exact["rows"] == 0 else None
        else:
            exact = None
            checker = None
            parent_timing = None
        row = {
            "variant": list(variant),
            "quality": quality,
            "stage": stage,
            "parent_checker": checker,
            "parent_exact": exact,
            "parent_timing": parent_timing,
        }
        variants.append(row)
        print(json.dumps(row), flush=True)
    valid = [row for row in variants if row["parent_timing"]]
    best = max(valid, key=lambda row: row["parent_timing"]["paired_saving_median_ms"]) if valid else None
    result = {
        "experiment": "E1369 dense2048 low1 accurate-Gram inverse root",
        "submission_sha256": digest,
        "baseline_checker": list(check_implementation(data, baseline_parent)),
        "checkpoint_shape": list(checkpoint.shape),
        "kwargs": kwargs,
        "variants": variants,
        "best": best,
        "decision": (
            "CONTINUE_TF32X3_GRAM" if best and best["parent_timing"]["paired_saving_median_ms"] >= 0.25
            else "NO_GO"
        ),
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
