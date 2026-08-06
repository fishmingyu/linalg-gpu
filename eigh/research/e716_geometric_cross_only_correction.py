"""Replace geometric full-Q Newton with an active352 cross correction."""

from __future__ import annotations

import contextlib, hashlib, json, statistics
from pathlib import Path
import torch
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e715_geometric_completion_newton_ablation import RAW
from utils import clear_l2_cache

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
ORIGINAL = sub._active352_completion
ROTATIONS = (None, 17, 5907, 99173, 20260703)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def cross_only(matrix, normalize=False):
    result = RAW(matrix)
    if normalize:
        result = sub.normalize_columns_(result)
    low = result[:, :, :352]
    high = result[:, :, 352:]
    cross = low.mT @ high
    torch.baddbmm(
        high, low, cross, beta=1.0, alpha=-1.0, out=high
    )
    return result


def projected(matrix):
    return cross_only(matrix, False)


def projected_normalized(matrix):
    return cross_only(matrix, True)


@contextlib.contextmanager
def patched(function):
    sub._active352_completion = function
    try:
        yield
    finally:
        sub._active352_completion = ORIGINAL


def matrix_for(rotation=None):
    declared = 780007 if rotation is None else _combine(780007, rotation)
    return generate_input(
        60,
        1024,
        0,
        benchmark_input_seed(declared),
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


def paired(matrix, function, pairs=32):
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
    result = {"experiment": "E716 geometric cross-only correction"}
    for name, function in (
        ("projected", projected),
        ("projected_normalized", projected_normalized),
    ):
        checks = []
        strict = True
        for rotation in ROTATIONS:
            matrix = actual if rotation is None else matrix_for(rotation)
            output = parent(matrix, function)
            check = check_implementation(matrix, output)
            finite = bool(
                torch.isfinite(output[0]).all()
                and torch.isfinite(output[1]).all()
            )
            row = {"rotation": rotation, "check": check, "finite": finite}
            checks.append(row); print(name, row, flush=True)
            strict &= bool(check[0] and finite)
            if not strict:
                break
        result[name] = {"checks": checks}
        if strict:
            result[name]["parent32"] = paired(actual, function)
    result["source_hash"] = source_hash()
    print(json.dumps(result, indent=2), flush=True)
    (ROOT / "results/e716_geometric_cross_only_correction.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
