"""Staged aggressive-growth plus cubic-polish sign for geometric n352."""

from __future__ import annotations

import contextlib, hashlib, json, statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e717_geometric_aggressive_sign import aggressive_update
from utils import clear_l2_cache

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
ORIGINAL = sub._e202_n352_symmetric_sign
ROTATIONS = (99173, 17, 5907, 20260703)
CONFIGS = tuple(
    (alpha, growth, polish)
    for alpha, growths in (
        (1.75, (11, 12, 13, 14)),
        (1.80, (10, 11, 12, 13, 14)),
        (1.85, (10, 11, 12, 13, 14)),
        (1.90, (10, 11, 12, 13)),
    )
    for growth in growths
    for polish in (2, 3)
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def make_sign(alpha, growth, polish):
    @torch.no_grad()
    def candidate(sign, steps):
        if steps != 26:
            return ORIGINAL(sign, steps)
        grid = (sign.shape[0], 21, 1)
        square = torch.empty_like(sign)
        buffer = torch.empty_like(sign)
        for index in range(growth + polish):
            sub._e202_n352_symmetric_square_kernel[grid](
                sign, square, n=352, block=64,
                num_warps=4, num_stages=1,
            )
            local_alpha = alpha if index < growth else 1.5
            aggressive_update[grid](
                sign, square, buffer,
                n=352, block=64, ALPHA=local_alpha,
                num_warps=4, num_stages=1,
            )
            sign, buffer = buffer, sign
        return sign
    return candidate


@contextlib.contextmanager
def patched(function):
    sub._e202_n352_symmetric_sign = function
    try:
        yield
    finally:
        sub._e202_n352_symmetric_sign = ORIGINAL


def matrix_for(rotation=None):
    declared = 780007 if rotation is None else _combine(780007, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared),
        "lapack_dense_geometric_spectrum",
    )


@torch.no_grad()
def parent(matrix, function=None):
    if function is None:
        return sub.custom_kernel(matrix)
    with patched(function):
        return sub.custom_kernel(matrix)


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, function, pairs=24):
    old = lambda: parent(matrix)
    new = lambda: parent(matrix, function)
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for label, fn in order:
            row[label] = elapsed(fn)
        production.append(row[False]); candidate.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(production),
        "candidate_median_ms": statistics.median(candidate),
        "saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples": production,
        "candidate_samples": candidate,
        "savings": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(source_hash())
    actual = matrix_for()
    worst = matrix_for(5907)
    result = {
        "experiment": "E718 staged geometric sign",
        "source_hash": source_hash(), "configs": {},
    }
    robust = []
    for alpha, growth, polish in CONFIGS:
        total = growth + polish
        key = f"a{alpha:.2f}_g{growth}_p{polish}_t{total}"
        function = make_sign(alpha, growth, polish)
        actual_check = check_implementation(actual, parent(actual, function))
        row = {"actual": actual_check}
        print(key, "actual", actual_check, flush=True)
        if actual_check[0]:
            worst_check = check_implementation(worst, parent(worst, function))
            row["rotation_5907"] = worst_check
            print(key, "rotation_5907", worst_check, flush=True)
            if worst_check[0]:
                robust.append((total, -polish, alpha, growth, key, function))
        result["configs"][key] = row
    for total, _, alpha, growth, key, function in sorted(robust)[:5]:
        checks = []
        strict = True
        for rotation in (99173, 17, 20260703):
            matrix = matrix_for(rotation)
            check = check_implementation(matrix, parent(matrix, function))
            checks.append({"rotation": rotation, "check": check})
            strict &= bool(check[0])
            print(key, rotation, check, flush=True)
            if not strict:
                break
        result["configs"][key]["remaining_rotations"] = checks
        if strict:
            result["configs"][key]["parent24"] = paired(actual, function)
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e718_geometric_staged_sign.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
