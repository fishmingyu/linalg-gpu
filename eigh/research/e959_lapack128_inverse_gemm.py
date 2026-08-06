"""E959: factor-once inverse plus TF32 GEMM for LAPACK child CQR128.

The production right solve repeats the same triangular recurrence for every
32-row tile.  LAPACK-even has 256-row RHS blocks.  This candidate solves the
128 identity rows once to form L^{-T}, then applies it to the complete RHS in
one batched TF32 GEMM.  The rankdef path is intentionally untouched because
its stronger CQR requirements did not tolerate the same performance mapping.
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
EXPECTED_HASH = "c7652c1325936216cb48dd24a028f9efbbc04b75ee7946925983053d142256e4"
NAME = "e959_lapack_inverse_lt128"
OUTPUT = ROOT / "results/e959_lapack128_inverse_gemm_c7652c13.json"
ORIGINAL = sub._lapack_child_cqr128


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source() -> str:
    result = (
        sub._N160_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 128;")
        .replace("constexpr int PANEL = 16;", "constexpr int PANEL = 32;")
        .replace("constexpr int ROWS = 32;", "constexpr int ROWS = 128;")
        .replace("constexpr int PITCH = 33;", "constexpr int PITCH = 129;")
        .replace("right_trsm160_block16_rows32", NAME)
    )
    old = """        const int row = row_base + local_row;
        rhs[column * PITCH + local_row] =
            row < rows ? source[(long long)row * N + column] : 0.0f;"""
    new = """        const int row = row_base + local_row;
        rhs[column * PITCH + local_row] =
            row < rows && row == column ? 1.0f : 0.0f;"""
    if result.count(old) != 1:
        raise RuntimeError("n128 TRSM initialization anchor changed")
    return result.replace(old, new, 1)


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def candidate(matrix: torch.Tensor):
    gram = matrix.mT @ matrix
    lower = torch.empty_like(gram)
    sub._e095_potrf128_kernel().launch(
        (matrix.shape[0], 1, 1),
        (128, 1, 1),
        (gram, lower, matrix.shape[0], 1.0e-6),
        shared_mem=(sub._E095_N128_TRI + 1) * 4,
    )
    inverse = torch.empty_like(lower)
    kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (matrix, lower, inverse, matrix.shape[0], 128),
        shared_mem=128 * 129 * 4,
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        return matrix @ inverse
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(enabled: bool):
    sub._lapack_child_cqr128 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._lapack_child_cqr128 = ORIGINAL


def matrix_for(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def parent(matrix: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(base, candidate_fn, pairs=32):
    base(); candidate_fn(); candidate_fn(); base(); torch.cuda.synchronize()
    a, b, savings = [], [], []
    for index in range(pairs):
        if index & 1:
            new = elapsed(candidate_fn); old = elapsed(base)
        else:
            old = elapsed(base); new = elapsed(candidate_fn)
        a.append(old); b.append(new); savings.append(old - new)
    return {
        "base_median_ms": statistics.median(a),
        "candidate_median_ms": statistics.median(b),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": a,
        "candidate_samples_ms": b,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    matrix = matrix_for()
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    timing = paired(
        lambda: parent(matrix, False),
        lambda: parent(matrix, True),
        pairs=32,
    ) if checker[0] else None
    rotations = []
    if timing is not None and timing["paired_saving_median_ms"] >= 0.20:
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
            local = matrix_for(rotation)
            local_checker = list(
                check_implementation(local, parent(local, True))
            )
            rotations.append(
                {"rotation": rotation, "checker": local_checker}
            )
            if not local_checker[0]:
                break
    decision = (
        "PROMOTE"
        if checker[0]
        and timing is not None
        and timing["paired_saving_median_ms"] >= 0.20
        and len(rotations) == 8
        and all(x["checker"][0] for x in rotations)
        else "NO_GO"
    )
    result = {
        "experiment": "E959 LAPACK n128 inverse plus TF32 GEMM",
        "submission_sha256": observed,
        "checker": checker,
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
