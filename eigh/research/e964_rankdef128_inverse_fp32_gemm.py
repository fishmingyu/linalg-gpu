"""E964: factor-once n128 inverse plus FP32 GEMM for rankdef CQR.

E959's TF32 application is profitable for LAPACK children but perturbs the
rankdef range enough to trigger repair.  This experiment retains the original
Gram precision and uses an FP32 GEMM to apply one explicitly solved L^{-T}.
"""

from __future__ import annotations

import contextlib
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
EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e964_rankdef128_inverse_fp32_gemm_bad6f6e3.json"
ORIGINAL = sub._rankdef_cqr128


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(
    matrix: torch.Tensor,
    *,
    ridge: float,
    gram_precision: str,
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    sub._e095_potrf128_kernel().launch(
        (matrix.shape[0], 1, 1),
        (128, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(sub._E095_N128_TRI + 1) * 4,
    )
    inverse = sub._e959_lapack_inverse_lt128(lower)
    torch.set_float32_matmul_precision("highest")
    try:
        return matrix @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(enabled):
    sub._rankdef_cqr128 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._rankdef_cqr128 = ORIGINAL


def matrix_for(rotation=None):
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    )


@torch.no_grad()
def parent(matrix, enabled, trace=False):
    calls = []
    original_eigh = torch.linalg.eigh
    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            calls.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)
    with patched(enabled):
        if trace:
            torch.linalg.eigh = traced
        try:
            output = sub.custom_kernel(matrix)
            torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original_eigh
    return output, calls


def elapsed(matrix, enabled):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output, _ = parent(matrix, enabled); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, pairs=28):
    parent(matrix, False); parent(matrix, True); parent(matrix, True); parent(matrix, False)
    old_samples, new_samples, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if not index & 1 else (True, False)
        row = {enabled: elapsed(matrix, enabled) for enabled in order}
        old_samples.append(row[False]); new_samples.append(row[True])
        savings.append(row[False] - row[True])
    return {
        "base_median_ms": statistics.median(old_samples),
        "candidate_median_ms": statistics.median(new_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": old_samples,
        "candidate_samples_ms": new_samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    matrix = matrix_for()
    base_output, base_fallbacks = parent(matrix, False, trace=True)
    output, fallbacks = parent(matrix, True, trace=True)
    base_checker = list(check_implementation(matrix, base_output))
    checker = list(check_implementation(matrix, output))
    timing = paired(matrix) if checker[0] and not fallbacks else None
    rotations = []
    if timing and timing["paired_saving_median_ms"] >= 0.30:
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
            local = matrix_for(rotation)
            local_output, local_fallbacks = parent(local, True, trace=True)
            local_checker = list(check_implementation(local, local_output))
            rotations.append({
                "rotation": rotation,
                "checker": local_checker,
                "full512_fallbacks": local_fallbacks,
            })
            if not local_checker[0] or local_fallbacks:
                break
    decision = (
        "PROMOTE"
        if checker[0]
        and not fallbacks
        and timing
        and timing["paired_saving_median_ms"] >= 0.30
        and timing["wins"] >= 21
        and len(rotations) == 8
        and all(item["checker"][0] and not item["full512_fallbacks"] for item in rotations)
        else "NO_GO"
    )
    result = {
        "experiment": "E964 rankdef n128 inverse plus FP32 GEMM",
        "submission_sha256": observed,
        "base_checker": base_checker,
        "checker": checker,
        "base_full512_fallbacks": base_fallbacks,
        "candidate_full512_fallbacks": fallbacks,
        "timing": timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
