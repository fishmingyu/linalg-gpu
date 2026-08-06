"""E875: single-stage high-degree Chebyshev null filter on current E864."""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "ca34738d2578bd97ab6b23bdc259a8934f91cab5532bd3db551473af60b05211"
OUTPUT = ROOT / "results/e875_rankdef_chebyshev18_ca34738d.json"
ORIGINAL = sub._rankdef_eigh_512_guarded
ORIGINAL_EIGH = torch.linalg.eigh
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def chebyshev_null(data, upper, degree):
    batch, n, _ = data.shape
    seed = torch.eye(n, device=data.device)[:, :128].expand(
        batch, -1, -1
    ).clone()

    def apply(value):
        # Map lambda in [0.1*upper, upper] to [-1,1].  The null point maps
        # to 11/9 > 1 and is exponentially amplified by T_degree.
        return (11.0 / 9.0) * value - (20.0 / 9.0) * (
            data @ value
        ) / upper[:, None, None]

    previous = seed
    current = apply(seed)
    for _ in range(2, degree + 1):
        following = 2.0 * apply(current) - previous
        previous, current = current, following
    return sub._rankdef_cqr128(
        current, ridge=1.0e-7, gram_precision="high"
    )


@torch.no_grad()
def candidate(data, degree):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch = data.shape[0]
        ratio = 10.0 ** (1.0 / 383.0)
        trace_constant = 0.1 * (ratio**384 - 1.0) / (ratio - 1.0)
        upper = data.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
        null = chebyshev_null(data, upper, degree)
        positive = sub._rankdef_householder_complement(null)
        projected = positive.mT @ data @ positive
        rotation, positive_values = sub._rankdef_positive384_fast(projected)
        vectors = torch.cat((null, positive @ rotation), dim=-1)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat(
            (torch.zeros((batch, 128), device=data.device), positive_values),
            dim=1,
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(degree):
    sub._rankdef_eigh_512_guarded = (
        ORIGINAL if degree is None else lambda data: candidate(data, degree)
    )
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "rankdef")


@torch.no_grad()
def parent(matrix, degree, audit=False):
    exact = []

    def wrapper(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            exact.append(int(value.shape[0]))
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = wrapper
    try:
        with patched(degree):
            output = sub.custom_kernel(matrix)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, degree, pairs=16):
    base = lambda: parent(matrix, None)[0]
    trial = lambda: parent(matrix, degree)[0]
    for fn in (base, trial, trial, base):
        out = fn(); del out
    torch.cuda.synchronize()
    bs, cs, savings = [], [], []
    for index in range(pairs):
        order = (("base", base), ("candidate", trial))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        bs.append(row["base"]); cs.append(row["candidate"])
        savings.append(row["base"] - row["candidate"])
    return {
        "pairs": pairs,
        "base_median_ms": statistics.median(bs),
        "candidate_median_ms": statistics.median(cs),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "base_samples_ms": bs,
        "candidate_samples_ms": cs,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    actual = matrix_for()
    base, base_exact = parent(actual, None, True)
    base_check = check_implementation(actual, base)
    result = {
        "experiment": "E875 single-stage Chebyshev null filter",
        "source_hash": observed,
        "baseline_check": base_check,
        "baseline_exact_batches": base_exact,
        "variants": {},
    }
    for degree in (14, 16, 18, 20, 22):
        theoretical_leakage = 1.0 / abs(
            math.cosh(degree * math.acosh(11.0 / 9.0))
        )
        error = None
        try:
            trial, exact = parent(actual, degree, True)
            check = check_implementation(actual, trial)
            finite = bool(torch.isfinite(trial[0]).all() and torch.isfinite(trial[1]).all())
            del trial
        except Exception as exc:
            error = repr(exc); exact = []; check = (False, error); finite = False
        safe_actual = bool(
            check[0] and finite and exact == base_exact
        )
        entry = {
            "degree": degree,
            "theoretical_relative_leakage": theoretical_leakage,
            "actual_check": check,
            "finite": finite,
            "exact_batches": exact,
            "fallback_parity": exact == base_exact,
            "error": error,
            "safe_actual": safe_actual,
            "rotations": [],
        }
        print(
            f"degree={degree} leakage={theoretical_leakage:.3g} "
            f"actual={check[0]} fallback={base_exact}/{exact}", flush=True
        )
        safe = safe_actual
        if safe_actual:
            for rotation in ROTATIONS:
                matrix = matrix_for(rotation)
                b, be = parent(matrix, None, True)
                t, te = parent(matrix, degree, True)
                bc = check_implementation(matrix, b)
                tc = check_implementation(matrix, t)
                row = {
                    "rotation": rotation,
                    "baseline_check": bc,
                    "candidate_check": tc,
                    "baseline_exact_batches": be,
                    "candidate_exact_batches": te,
                    "fallback_parity": be == te,
                }
                row["passed"] = bool(bc[0] and tc[0] and be == te)
                safe &= row["passed"]
                entry["rotations"].append(row)
                print(
                    f"  rotation={rotation} pass={row['passed']} "
                    f"fallback={be}/{te}", flush=True
                )
                del b, t, matrix
                if not safe:
                    break
        entry["safe"] = safe
        entry["parent_timing"] = paired(actual, degree) if safe else None
        if entry["parent_timing"]:
            print(entry["parent_timing"], flush=True)
        result["variants"][str(degree)] = entry
    winners = [
        degree for degree, entry in result["variants"].items()
        if entry["safe"] and entry["parent_timing"]
        and entry["parent_timing"]["paired_saving_median_ms"] >= 0.75
        and entry["parent_timing"]["wins"] >= 12
    ]
    result["winners"] = winners
    result["decision"] = "PROMOTE" if winners else "NO_GO"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("decision", result["decision"], winners, flush=True)


if __name__ == "__main__":
    main()
