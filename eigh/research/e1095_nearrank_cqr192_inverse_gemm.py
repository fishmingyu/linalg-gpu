"""E1095: replace six wide CQR192 solves by inverse-once plus GEMM."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "a7e58fd29e56773d74932402629192bbd8e268aaf0ec326673a0487e8121c414"
OUTPUT = ROOT / "results/e1095_nearrank_cqr192_inverse_gemm.json"
ORIGINAL = sub._rankdef_cqr192


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix(rotation=None):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(60, 1024, 0, benchmark_input_seed(declared), "nearrank")


@torch.no_grad()
def candidate(
    matrix, *, ridge=1.0e-6, gram_precision="highest", product_precision="highest"
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    sub._rankdef_potrf192_kernel().launch(
        (matrix.shape[0], 1, 1), (256, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
    )
    identity = torch.eye(192, device=matrix.device, dtype=matrix.dtype)
    identity = identity.expand(matrix.shape[0], -1, -1).clone()
    inverse_transpose = sub._rankdef_right_solve192(identity, lower)
    torch.set_float32_matmul_precision(product_precision)
    try:
        return matrix @ inverse_transpose
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(precision):
    calls = []
    if precision is None:
        replacement = ORIGINAL
    else:
        def replacement(matrix, *, ridge=1.0e-6, gram_precision="highest"):
            calls.append(list(matrix.shape))
            return candidate(
                matrix, ridge=ridge, gram_precision=gram_precision,
                product_precision=precision,
            )
    sub._rankdef_cqr192 = replacement
    try:
        yield calls
    finally:
        sub._rankdef_cqr192 = ORIGINAL


@torch.no_grad()
def parent(data, precision):
    with patched(precision) as calls:
        output = sub.custom_kernel(data)
    return output, calls


def elapsed(data, precision):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output, _ = parent(data, precision); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(data, precision, pairs=24):
    for selected in (None, precision, precision, None):
        output, _ = parent(data, selected); del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (None, precision) if not index & 1 else (precision, None)
        row = {selected: elapsed(data, selected) for selected in order}
        base.append(row[None]); trial.append(row[precision]); savings.append(row[None] - row[precision])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    variants = {}
    for precision in ("highest", "high"):
        output, calls = parent(data, precision)
        checker = list(check_implementation(data, output)); del output
        timing = paired(data, precision) if checker[0] and len(calls) == 6 else None
        variants[precision] = {"calls": calls, "checker": checker, "timing": timing}
        print(precision, json.dumps(variants[precision]), flush=True)
    result = {
        "experiment": "E1095 nearrank CQR192 inverse plus GEMM",
        "submission_sha256": EXPECTED,
        "variants": variants,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
