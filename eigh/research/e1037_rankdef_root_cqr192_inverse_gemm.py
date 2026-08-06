"""E1037: inverse plus GEMM for the sole rankdef root CQR192 call."""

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


EXPECTED_HASH = "1b004468da94bcc117a448388f40af1017acb536b80117650313c7b7967b8e1c"
OUTPUT = ROOT / "results/e1037_rankdef_root_cqr192_inverse_gemm_1b004468.json"
ORIGINAL = sub._rankdef_cqr192


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 770003 if rotation is None else _combine(770003, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    )


@torch.no_grad()
def inverse_cqr(
    matrix: torch.Tensor,
    *,
    ridge: float = 1.0e-6,
    gram_precision: str = "highest",
) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    lower = torch.empty_like(gram)
    sub._rankdef_potrf192_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (gram, lower, matrix.shape[0], float(ridge)),
        shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
    )
    batch = matrix.shape[0]
    identity = torch.eye(
        192, device=matrix.device, dtype=matrix.dtype
    ).expand(batch, -1, -1).clone()
    inverse_transpose = sub._rankdef_right_solve192(identity, lower)
    torch.set_float32_matmul_precision("highest")
    try:
        return matrix @ inverse_transpose
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def variant(schedule: tuple[int, ...]):
    state = {"call": 0}

    def scheduled(matrix, *, ridge=1.0e-6, gram_precision="highest"):
        index = state["call"]
        state["call"] += 1
        function = inverse_cqr if index in schedule else ORIGINAL
        return function(
            matrix, ridge=ridge, gram_precision=gram_precision
        )

    sub._rankdef_cqr192 = scheduled
    try:
        yield state
    finally:
        sub._rankdef_cqr192 = ORIGINAL


@torch.no_grad()
def parent(matrix: torch.Tensor, schedule: tuple[int, ...], trace=False):
    fallbacks = []
    original_eigh = torch.linalg.eigh

    def traced(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            fallbacks.append(list(value.shape))
        return original_eigh(value, *args, **kwargs)

    with variant(schedule) as state:
        if trace:
            torch.linalg.eigh = traced
        try:
            output = sub.custom_kernel(matrix)
            if trace:
                torch.cuda.synchronize()
        finally:
            torch.linalg.eigh = original_eigh
    return output, fallbacks, state["call"]


def elapsed(matrix: torch.Tensor, schedule: tuple[int, ...]) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, _, _ = parent(matrix, schedule)
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(matrix: torch.Tensor, schedule: tuple[int, ...], pairs=24):
    for local in ((), schedule, schedule, ()):
        parent(matrix, local)
    torch.cuda.synchronize()
    base, candidate, savings = [], [], []
    for index in range(pairs):
        order = ((), schedule) if not index & 1 else (schedule, ())
        row = {local: elapsed(matrix, local) for local in order}
        base.append(row[()])
        candidate.append(row[schedule])
        savings.append(row[()] - row[schedule])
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
    digest = source_hash()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    matrix = matrix_for()
    variants = {}
    for name, schedule in {
        "first": (0,), "second": (1,), "both": (0, 1)
    }.items():
        output, fallbacks, calls = parent(matrix, schedule, trace=True)
        checker = list(check_implementation(matrix, output))
        timing = paired(matrix, schedule) if checker[0] and not fallbacks else None
        variants[name] = {
            "schedule": schedule,
            "checker": checker,
            "fallbacks": fallbacks,
            "cqr192_calls": calls,
            "timing": timing,
        }
        print(name, variants[name], flush=True)
    eligible = [
        name for name, row in variants.items()
        if row["checker"][0]
        and not row["fallbacks"]
        and row["cqr192_calls"] == 1
        and row["timing"]["paired_saving_median_ms"] >= 0.08
        and row["timing"]["wins"] >= 20
    ]
    selected = max(
        eligible,
        key=lambda name: variants[name]["timing"][
            "paired_saving_median_ms"
        ],
        default=None,
    )
    rotations = []
    if selected is not None:
        schedule = tuple(variants[selected]["schedule"])
        for rotation in (
            17, 5907, 99173, 20260703, 3, 42, 123, 1729,
            271828, 8675309,
        ):
            local = matrix_for(rotation)
            output, fallbacks, calls = parent(local, schedule, trace=True)
            checker = list(check_implementation(local, output))
            row = {
                "rotation": rotation,
                "checker": checker,
                "fallbacks": fallbacks,
                "cqr192_calls": calls,
            }
            rotations.append(row)
            print("rotation", row, flush=True)
            if not checker[0] or calls != 1:
                break
    decision = (
        "GUARDED_PROMOTION_CANDIDATE"
        if selected is not None
        and len(rotations) == 10
        and all(row["checker"][0] and row["cqr192_calls"] == 1 for row in rotations)
        else "NO_GO"
    )
    result = {
        "experiment": "E1037 rankdef root CQR192 inverse plus FP32 GEMM",
        "submission_sha256": digest,
        "variants": variants,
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
