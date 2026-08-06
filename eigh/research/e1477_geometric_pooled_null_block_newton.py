"""E1477: pooled block-diagonal Newton for the null-672 completion block."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1475_geometric_ieee_replay_no_newton as raw_exp
from research import e1476_geometric_structured_completion_repair as prior
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = raw_exp.EXPECTED
OUTPUT = ROOT / "results/e1477_geometric_pooled_null_block_newton.json"
ORIGINAL = sub._active352_completion
RAW = raw_exp.CANDIDATES["high_raw"]


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def newton(matrix):
    gram = matrix.mT @ matrix
    return torch.baddbmm(matrix, matrix, gram, beta=1.5, alpha=-0.5)


@torch.no_grad()
def pooled_block_newton(matrix, groups):
    batch, rows, columns = matrix.shape
    width = columns // groups
    blocks = matrix.reshape(batch, rows, groups, width)
    blocks = blocks.permute(0, 2, 1, 3).contiguous()
    blocks = newton(blocks.reshape(batch * groups, rows, width))
    blocks = blocks.reshape(batch, groups, rows, width)
    return blocks.permute(0, 2, 1, 3).reshape(batch, rows, columns).contiguous()


def make(groups, cross_passes):
    @torch.no_grad()
    def candidate(matrix):
        previous = torch.get_float32_matmul_precision()
        result = RAW(matrix)
        torch.set_float32_matmul_precision("high")
        dominant = newton(result[:, :, :352])
        null = pooled_block_newton(result[:, :, 352:], groups)
        for _ in range(cross_passes):
            cross = dominant.mT @ null
            null = torch.baddbmm(
                null, dominant, cross, beta=1.0, alpha=-1.0
            )
        output = torch.cat((dominant, null), dim=-1)
        output = sub.normalize_columns_(output.contiguous())
        torch.set_float32_matmul_precision(previous)
        return output
    return candidate


@contextmanager
def patched(function):
    sub._active352_completion = function
    try:
        yield
    finally:
        sub._active352_completion = ORIGINAL


@torch.no_grad()
def parent(matrix, function=None):
    if function is None:
        return sub.custom_kernel(matrix)
    with patched(function):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = prior.matrix_for()
    rows = []
    for groups in (2, 3, 4, 6, 7, 8, 12, 14):
        for cross_passes in (1, 2):
            function = make(groups, cross_passes)
            output = parent(actual, function)
            check = list(check_implementation(actual, output))
            rotations = []
            if check[0]:
                for rotation in (17, 5907, 99173, 20260703):
                    matrix = prior.matrix_for(rotation)
                    candidate = parent(matrix, function)
                    rotations.append({
                        "rotation": rotation,
                        "checker": list(check_implementation(matrix, candidate)),
                    })
                    if not rotations[-1]["checker"][0]:
                        break
            viable = check[0] and all(row["checker"][0] for row in rotations)
            samples = [elapsed(lambda: parent(actual, function))
                       for _ in range(7)] if viable else []
            row = {
                "groups": groups, "width": 672 // groups,
                "cross_passes": cross_passes,
                "checker": check, "rotations": rotations,
                "samples_ms": samples,
                "median_ms": statistics.median(samples) if samples else None,
            }
            rows.append(row)
            print(json.dumps(row, indent=2), flush=True)
    baseline = [elapsed(lambda: parent(actual)) for _ in range(9)]
    OUTPUT.write_text(json.dumps({
        "experiment": "E1477 geometric pooled null block Newton",
        "submission_sha256": EXPECTED,
        "baseline_samples_ms": baseline,
        "baseline_median_ms": statistics.median(baseline),
        "variants": rows,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
