"""E819: replace LAPACK child's cubic+quintic prefix by one septic."""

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
from research.e818_dense512_septic_sign import septic_sign
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
OUTPUT = ROOT / "results/e819_lapack_septic_sign.json"
ORIGINAL = sub._lapack_even_child_one_sided256


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def make_candidate():
    source = inspect.getsource(ORIGINAL).replace(
        "def _lapack_even_child_one_sided256(\n    matrix: torch.Tensor, **_\n) -> tuple[torch.Tensor, torch.Tensor]:",
        "def _e819_lapack_child(\n"
        "    matrix: torch.Tensor, *, septic_slope: float, **_\n"
        ") -> tuple[torch.Tensor, torch.Tensor]:",
        1,
    )
    old = """    for _ in range(1):
        square = sign @ sign
        sign = torch.baddbmm(
            sign, sign, square, beta=1.5, alpha=-0.5
        )
    sign = _quintic_sign_corrected_step(sign)
"""
    new = """    sign = septic_sign(sign, septic_slope)
"""
    if source.count(old) != 1:
        raise RuntimeError("LAPACK child sign anchor changed")
    namespace = dict(sub.__dict__)
    namespace["septic_sign"] = septic_sign
    exec(source.replace(old, new, 1), namespace)
    return namespace["_e819_lapack_child"]


CANDIDATE = make_candidate()


@contextlib.contextmanager
def patched(slope):
    sub._lapack_even_child_one_sided256 = (
        ORIGINAL if slope is None else
        lambda matrix, **kwargs: CANDIDATE(
            matrix, septic_slope=slope, **kwargs
        )
    )
    try:
        yield
    finally:
        sub._lapack_even_child_one_sided256 = ORIGINAL


def matrix_for(rotation=None):
    declared = 780001 if rotation is None else _combine(780001, rotation)
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


@torch.no_grad()
def call(matrix, slope):
    with patched(slope):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(matrix, slope, pairs):
    call(matrix, None); call(matrix, slope); call(matrix, slope); call(matrix, None)
    old, new, savings = [], [], []
    for index in range(pairs):
        order = ((False, None), (True, slope))
        if index & 1: order = tuple(reversed(order))
        row = {}
        for label, value in order:
            row[label] = elapsed(lambda value=value: call(matrix, value))
        old.append(row[False]); new.append(row[True]); savings.append(row[False]-row[True])
    return {
        "old_median_ms": statistics.median(old),
        "new_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(x > 0 for x in savings),
        "old_samples_ms": old, "new_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED_HASH: raise RuntimeError(source_hash())
    if int(torch.cuda.current_stream().cuda_stream) != int(torch.cuda.default_stream().cuda_stream):
        raise RuntimeError("default stream required")
    matrix = matrix_for()
    rows = {}
    for slope in (3.0, 3.2, 3.4, 3.6):
        checker = list(check_implementation(matrix, call(matrix, slope)))
        rows[str(slope)] = {
            "checker": checker,
            "timing": paired(matrix, slope, 8) if checker[0] else None,
        }
        print(slope, rows[str(slope)], flush=True)
    eligible = [x for x in (3.0,3.2,3.4,3.6) if rows[str(x)]["checker"][0]]
    best = max(eligible, key=lambda x: rows[str(x)]["timing"]["paired_saving_median_ms"])
    formal = paired(matrix, best, 20)
    rotations = []
    for rotation in (17,5907,99173,20260703,271828,314159,1618033):
        checker = list(check_implementation(matrix_for(rotation), call(matrix_for(rotation), best)))
        rotations.append({"rotation": rotation, "checker": checker})
        print(rotation, checker, flush=True)
        if not checker[0]: break
    result = {
        "experiment": "E819 LAPACK corrected septic sign", "submission_sha256": EXPECTED_HASH,
        "rows": rows, "best": best, "formal": formal, "rotations": rotations,
        "submission_sha256_at_finish": source_hash(), "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
