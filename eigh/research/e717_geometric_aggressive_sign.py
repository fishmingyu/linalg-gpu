"""Coefficient/step co-design for the geometric n352 matrix-sign leaf."""

from __future__ import annotations

import contextlib, hashlib, json, statistics
from pathlib import Path
import torch
import triton
import triton.language as tl
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
ORIGINAL = sub._e202_n352_symmetric_sign
ROTATIONS = (99173, 17, 5907, 20260703)
CONFIGS = (
    (1.60, 21), (1.60, 20), (1.60, 19), (1.60, 18),
    (1.70, 20), (1.70, 19), (1.70, 18), (1.70, 17),
    (1.75, 20), (1.75, 19), (1.75, 18), (1.75, 17), (1.75, 16),
    (1.80, 20), (1.80, 19), (1.80, 18), (1.80, 17), (1.80, 16),
    (1.85, 21), (1.85, 20), (1.85, 19), (1.85, 18),
    (1.90, 23), (1.90, 22), (1.90, 21), (1.90, 20),
)


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@triton.jit
def aggressive_update(
    matrix, square, output,
    n: tl.constexpr, block: tl.constexpr, ALPHA: tl.constexpr,
):
    batch = tl.program_id(0)
    tile = tl.program_id(1)
    tile_m = tl.where(
        tile < 6, 0,
        tl.where(tile < 11, 1,
        tl.where(tile < 15, 2,
        tl.where(tile < 18, 3, tl.where(tile < 20, 4, 5))))
    )
    base = tl.where(
        tile_m == 0, 0,
        tl.where(tile_m == 1, 6,
        tl.where(tile_m == 2, 11,
        tl.where(tile_m == 3, 15, tl.where(tile_m == 4, 18, 20))))
    )
    tile_n = tile_m + tile - base
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    accumulator = tl.zeros((block, block), tl.float32)
    for start in tl.range(0, n, block, num_stages=3):
        inner = start + tl.arange(0, block)
        left = tl.load(
            matrix + batch*n*n + rows[:, None]*n + inner[None, :],
            mask=(rows[:, None] < n) & (inner[None, :] < n), other=0.0,
        )
        right = tl.load(
            square + batch*n*n + inner[:, None]*n + cols[None, :],
            mask=(inner[:, None] < n) & (cols[None, :] < n), other=0.0,
        )
        accumulator += tl.dot(left, right)
    mask = (rows[:, None] < n) & (cols[None, :] < n)
    old = tl.load(
        matrix + batch*n*n + rows[:, None]*n + cols[None, :],
        mask=mask, other=0.0,
    ).to(tl.float32)
    result = ALPHA * old + (1.0 - ALPHA) * accumulator
    if tile_n == tile_m:
        result = 0.5 * (result + tl.trans(result))
    tl.store(
        output + batch*n*n + rows[:, None]*n + cols[None, :],
        result, mask=mask,
    )
    tl.store(
        output + batch*n*n + cols[:, None]*n + rows[None, :],
        tl.trans(result), mask=tl.trans(mask),
    )


def make_sign(alpha, candidate_steps):
    @torch.no_grad()
    def candidate(sign, steps):
        if steps != 26:
            return ORIGINAL(sign, steps)
        grid = (sign.shape[0], 21, 1)
        square = torch.empty_like(sign)
        buffer = torch.empty_like(sign)
        for _ in range(candidate_steps):
            sub._e202_n352_symmetric_square_kernel[grid](
                sign, square, n=352, block=64,
                num_warps=4, num_stages=1,
            )
            aggressive_update[grid](
                sign, square, buffer, n=352, block=64, ALPHA=alpha,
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
    result = {
        "experiment": "E717 geometric aggressive matrix-sign",
        "configs": {}, "source_hash": source_hash(),
    }
    robust = []
    for alpha, steps in CONFIGS:
        key = f"a{alpha:.2f}_s{steps}"
        function = make_sign(alpha, steps)
        output = parent(actual, function)
        check = check_implementation(actual, output)
        row = {"actual": check}
        print(key, "actual", check, flush=True)
        if check[0]:
            worst = matrix_for(99173)
            worst_check = check_implementation(worst, parent(worst, function))
            row["rotation_99173"] = worst_check
            print(key, "rotation_99173", worst_check, flush=True)
            if worst_check[0]:
                robust.append((steps, alpha, key, function))
        result["configs"][key] = row
    for steps, alpha, key, function in sorted(robust)[:4]:
        checks = []
        strict = True
        for rotation in ROTATIONS[1:]:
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
    (ROOT / "results/e717_geometric_aggressive_sign.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
