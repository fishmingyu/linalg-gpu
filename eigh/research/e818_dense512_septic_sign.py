"""E818: one fewer n320 sign GEMM via a corrected septic step.

The production schedule is four cubics, a corrected quintic, and a final
cubic.  This candidate uses three cubics, a four-GEMM septic with comparable
small-signal gain, and the same final cubic.  Production is patched only in
process; submission.py is never edited.
"""

from __future__ import annotations

import contextlib
import hashlib
import inspect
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
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e818_dense512_septic_sign.json"
ORIGINAL_SPLIT = sub._e083_split320


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def septic_sign(sign: torch.Tensor, slope: float) -> torch.Tensor:
    """p7 with p(1)=1, p'(1)=p''(1)=0 in four GEMMs."""
    cubic = 35.0 / 8.0 - 3.0 * slope
    quintic = 3.0 * slope - 21.0 / 4.0
    septic = 15.0 / 8.0 - slope
    square = torch.bmm(sign, sign)
    fourth = torch.bmm(square, square)
    sixth = torch.bmm(fourth, square)
    polynomial = square.mul(cubic)
    polynomial.add_(fourth, alpha=quintic)
    polynomial.add_(sixth, alpha=septic)
    polynomial.diagonal(dim1=-2, dim2=-1).add_(slope)
    return torch.bmm(sign, polynomial)


def make_candidate():
    source = inspect.getsource(sub._e083_split320_impl)
    source = source.replace(
        "def _e083_split320_impl(\n    projected: torch.Tensor, *, skip_first_checkpoint: bool\n) -> output_t:",
        "def _e818_split320_impl(\n"
        "    projected: torch.Tensor, *, skip_first_checkpoint: bool,\n"
        "    septic_slope: float,\n"
        ") -> output_t:",
        1,
    )
    old = """    for _ in range(4):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    sign = _quintic_sign_corrected_step(sign)
"""
    new = """    for _ in range(3):
        square = torch.bmm(sign, sign)
        sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
    sign = septic_sign(sign, septic_slope)
"""
    if source.count(old) != 1:
        raise RuntimeError("current dense512 sign anchor changed")
    namespace = dict(sub.__dict__)
    namespace["septic_sign"] = septic_sign
    exec(source.replace(old, new, 1), namespace)
    return namespace["_e818_split320_impl"]


CANDIDATE = make_candidate()


@contextlib.contextmanager
def patched(slope: float | None):
    if slope is None:
        sub._e083_split320 = ORIGINAL_SPLIT
    else:
        sub._e083_split320 = lambda projected: CANDIDATE(
            projected,
            skip_first_checkpoint=True,
            septic_slope=slope,
        )
    try:
        yield
    finally:
        sub._e083_split320 = ORIGINAL_SPLIT


@torch.no_grad()
def call(matrix: torch.Tensor, slope: float | None):
    with patched(slope):
        return sub.custom_kernel(matrix)


def matrix_for(rotation: int | None = None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


def elapsed(function) -> float:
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


def paired(matrix: torch.Tensor, slope: float, pairs: int = 16) -> dict:
    call(matrix, None)
    call(matrix, slope)
    call(matrix, slope)
    call(matrix, None)
    old, new, savings = [], [], []
    for index in range(pairs):
        order = ((False, None), (True, slope))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for candidate, value in order:
            local[candidate] = elapsed(lambda value=value: call(matrix, value))
        old.append(local[False])
        new.append(local[True])
        savings.append(local[False] - local[True])
    return {
        "old_median_ms": statistics.median(old),
        "new_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(value > 0.0 for value in savings),
        "old_samples_ms": old,
        "new_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("E818 requires the default CUDA stream")

    matrix = matrix_for()
    rows = {}
    for slope in (3.0, 3.2, 3.4, 3.6):
        output = call(matrix, slope)
        checker = list(check_implementation(matrix, output))
        timing = paired(matrix, slope, pairs=8) if checker[0] else None
        rows[str(slope)] = {"checker": checker, "timing": timing}
        print(slope, rows[str(slope)], flush=True)

    eligible = [
        slope for slope in (3.0, 3.2, 3.4, 3.6)
        if rows[str(slope)]["checker"][0]
    ]
    best = max(
        eligible,
        key=lambda slope: rows[str(slope)]["timing"]["paired_saving_median_ms"],
    )
    formal = paired(matrix, best, pairs=20)
    rotations = []
    for rotation in (17, 5907, 99173, 20260703, 271828, 314159):
        local = matrix_for(rotation)
        checker = list(check_implementation(local, call(local, best)))
        rotations.append({"rotation": rotation, "checker": checker})
        print("rotation", rotation, checker, flush=True)
        if not checker[0]:
            break

    result = {
        "experiment": "E818 dense512 corrected septic sign",
        "submission_sha256": EXPECTED_HASH,
        "slope_rows": rows,
        "selected_slope": best,
        "formal_parent": formal,
        "rotations": rotations,
        "submission_sha256_at_finish": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
