"""E1045: replace mixed512 clustered CQR170 system POTRF/TRSM.

The candidate specializes the existing owned block16 n160 CUDA templates to
the actual 512x170 clustered range.  It changes no route or iteration count.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "dc1bf854b36d25846d25ea00afeaccc3112d80cf352463f05edd67e026ac1442"
OUTPUT = ROOT / "results/e1045_mixed512_clustered_cqr170_dc1bf854.json"
POTRF_NAME = "e1045_potrf170_block16_ridge"
TRSM_NAME = "e1045_right_trsm170_block16_rows32"
ORIGINAL_CQR = sub.cholesky_orthonormalize


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_kernels():
    source = (
        sub._N160_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 170;")
        .replace("potrf160_block16_ridge", POTRF_NAME)
        .replace("right_trsm160_block16_rows32", TRSM_NAME)
    )
    image = sub._fast_nvrtc_compile(source, POTRF_NAME)
    return sub.CUDAKernel(image, POTRF_NAME), sub.CUDAKernel(image, TRSM_NAME)


POTRF, TRSM = build_kernels()


@torch.no_grad()
def candidate_cqr170(matrix, *, ridge=1.0e-6, gram_precision="high"):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    POTRF.launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(170 * 170 + 1) * 4,
    )
    output = torch.empty_like(matrix)
    TRSM.launch(
        (matrix.shape[0], (matrix.shape[1] + 31) // 32, 1),
        (256, 1, 1),
        (matrix, lower, output, matrix.shape[0], matrix.shape[1]),
        shared_mem=170 * 33 * 4,
    )
    return output


@contextmanager
def patched(enabled):
    def wrapper(matrix, **kwargs):
        if matrix.shape[-1] == 170:
            return candidate_cqr170(
                matrix,
                ridge=float(kwargs.get("ridge", 1.0e-6)),
                gram_precision=str(kwargs.get("gram_precision", "highest")),
            )
        return ORIGINAL_CQR(matrix, **kwargs)

    sub.cholesky_orthonormalize = wrapper if enabled else ORIGINAL_CQR
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, pairs=16):
    for function in (base, candidate, candidate, base):
        output = function(); del output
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


@torch.no_grad()
def main():
    if source_hash() != EXPECTED:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    captured = []

    def capture(matrix, **kwargs):
        if matrix.shape[-1] == 170:
            captured.append((matrix.detach().clone(), dict(kwargs)))
        return ORIGINAL_CQR(matrix, **kwargs)

    sub.cholesky_orthonormalize = capture
    try:
        baseline = sub.custom_kernel(data)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} CQR170 calls")
    matrix, kwargs = captured[0]
    base_stage = lambda: ORIGINAL_CQR(matrix, **kwargs)
    trial_stage = lambda: candidate_cqr170(
        matrix,
        ridge=float(kwargs.get("ridge", 1.0e-6)),
        gram_precision=str(kwargs.get("gram_precision", "highest")),
    )
    q0 = base_stage(); q1 = trial_stage()
    differences = {
        "max_abs": float((q0 - q1).abs().amax()),
        "gram_l1_base": float((q0.mT @ q0 - torch.eye(170, device=q0.device)).abs().sum(1).amax()),
        "gram_l1_candidate": float((q1.mT @ q1 - torch.eye(170, device=q1.device)).abs().sum(1).amax()),
    }
    del q0, q1
    stage = paired(base_stage, trial_stage, 20)

    def parent(enabled):
        with patched(enabled):
            return sub.custom_kernel(data)

    trial_parent = parent(True)
    checker = list(check_implementation(data, trial_parent))
    parent_difference = {
        "q_max_abs": float((baseline[0] - trial_parent[0]).abs().amax()),
        "l_max_abs": float((baseline[1] - trial_parent[1]).abs().amax()),
    }
    parent = (
        paired(lambda: parent(False), lambda: parent(True), 16)
        if checker[0] and stage["paired_saving_median_ms"] >= 0.15
        else None
    )
    result = {
        "experiment": "E1045 mixed512 clustered fixed n170 CQR",
        "submission_sha256": EXPECTED,
        "matrix_shape": list(matrix.shape),
        "kwargs": kwargs,
        "differences": differences,
        "stage": stage,
        "checker": checker,
        "parent_difference": parent_difference,
        "parent": parent,
        "decision": (
            "CONTINUE_ROTATIONS"
            if parent and parent["paired_saving_median_ms"] >= 0.10
            else "NO_GO"
        ),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
