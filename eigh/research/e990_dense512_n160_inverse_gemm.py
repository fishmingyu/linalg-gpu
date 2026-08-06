"""E990: replace the final dense512 n160 panel TRSM with inverse + GEMM.

The active dense512 path skips checkpoint zero, uses the half2 solve at
checkpoint one, and an FP32 panel TRSM at checkpoint two.  This experiment
changes only the final checkpoint.  It factors the same FP32 Gram matrix,
forms inv(L.T) by solving an identity with the existing owned kernel, and
applies that inverse with one batched GEMM.  The production submission is
never edited.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e990_dense512_n160_inverse_gemm_bad6f6e3.json"
ORIGINAL_FACTORY = sub._e083_checkpoint_orthogonalizer160


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


def inverse_checkpoint(matrix: torch.Tensor, precision: str) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = sub._e083_potrf160(gram, 1.0e-8)
    batch = matrix.shape[0]
    identity = torch.eye(
        160, device=matrix.device, dtype=matrix.dtype
    ).expand(batch, -1, -1).clone()
    inverse_transpose = sub._e083_trsm160(identity, lower)
    torch.set_float32_matmul_precision(precision)
    try:
        return matrix @ inverse_transpose
    finally:
        torch.set_float32_matmul_precision(previous)


def candidate_factory(start_checkpoint: int = 0, precision: str = "highest"):
    schedules = ((3.0e-6,), (3.0e-7,), (1.0e-8,), (1.0e-8,))
    state = {"checkpoint": start_checkpoint}

    def orthogonalize(matrix: torch.Tensor) -> torch.Tensor:
        checkpoint = min(state["checkpoint"], 3)
        state["checkpoint"] += 1
        if checkpoint >= 2:
            return inverse_checkpoint(matrix, precision)
        result = matrix
        for ridge in schedules[checkpoint]:
            previous = torch.get_float32_matmul_precision()
            torch.set_float32_matmul_precision("highest")
            gram = result.mT @ result
            torch.set_float32_matmul_precision(previous)
            result = sub._e106_trsm160_half2(
                result, sub._e083_potrf160(gram, ridge)
            )
        return result

    return orthogonalize


@contextlib.contextmanager
def variant(precision: str | None):
    if precision is None:
        sub._e083_checkpoint_orthogonalizer160 = ORIGINAL_FACTORY
    else:
        sub._e083_checkpoint_orthogonalizer160 = (
            lambda start_checkpoint=0: candidate_factory(
                start_checkpoint, precision
            )
        )
    try:
        yield
    finally:
        sub._e083_checkpoint_orthogonalizer160 = ORIGINAL_FACTORY


@torch.no_grad()
def parent(matrix: torch.Tensor, precision: str | None):
    with variant(precision):
        return sub.custom_kernel(matrix)


def elapsed(matrix: torch.Tensor, precision: str | None) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = parent(matrix, precision)
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(matrix: torch.Tensor, precision: str, pairs: int = 20):
    for mode in (None, precision, precision, None):
        parent(matrix, mode)
    torch.cuda.synchronize()
    base, candidate, savings = [], [], []
    for index in range(pairs):
        order = (None, precision) if not index & 1 else (precision, None)
        row = {mode: elapsed(matrix, mode) for mode in order}
        base.append(row[None])
        candidate.append(row[precision])
        savings.append(row[None] - row[precision])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": candidate,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    matrix = matrix_for()
    rows = {}
    for precision in ("highest", "high"):
        output = parent(matrix, precision)
        checker = list(check_implementation(matrix, output))
        timing = paired(matrix, precision) if checker[0] else None
        rows[precision] = {"checker": checker, "timing": timing}
        print(precision, rows[precision], flush=True)
    eligible = [
        precision for precision, row in rows.items()
        if row["checker"][0]
        and row["timing"]["paired_saving_median_ms"] >= 0.15
        and row["timing"]["wins"] >= 15
    ]
    rotations = []
    selected = max(
        eligible,
        key=lambda precision: rows[precision]["timing"][
            "paired_saving_median_ms"
        ],
        default=None,
    )
    if selected is not None:
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
            local = matrix_for(rotation)
            checker = list(
                check_implementation(local, parent(local, selected))
            )
            rotations.append({"rotation": rotation, "checker": checker})
            print("rotation", rotations[-1], flush=True)
            if not checker[0]:
                break
    decision = (
        "PROMOTE"
        if selected is not None
        and len(rotations) == 8
        and all(row["checker"][0] for row in rotations)
        else "NO_GO"
    )
    result = {
        "experiment": "E990 dense512 final n160 inverse plus GEMM",
        "submission_sha256": observed,
        "variants": rows,
        "selected": selected,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
