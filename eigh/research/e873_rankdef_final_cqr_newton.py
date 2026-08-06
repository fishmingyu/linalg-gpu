"""E873: replace rankdef512's final null128 CQR by Newton polar steps.

Unlike the rejected normalization-only ablation, this retains a full Gram
error correction.  It screens TF32 and IEEE-FP32 one/two-step variants on the
actual evaluator seed and four global seed rotations before timing the parent.
"""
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
EXPECTED_HASH = "ca34738d2578bd97ab6b23bdc259a8934f91cab5532bd3db551473af60b05211"
OUTPUT = ROOT / "results/e873_rankdef_final_cqr_newton_ca34738d.json"
DECLARED_SEED = 770003
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_CQR = sub._rankdef_cqr128
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def newton_polar(matrix: torch.Tensor, steps: int, precision: str):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        q = matrix
        for _ in range(steps):
            gram = q.mT @ q
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            q = q @ gram
        return q
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(variant: tuple[int, str] | None):
    state = {"calls": 0}

    def wrapper(matrix: torch.Tensor, *, ridge: float, gram_precision: str):
        index = state["calls"]
        state["calls"] += 1
        # The outer null range has exactly three CQR128 checkpoints.  Only
        # replace index two; initial and middle conditioning remain unchanged.
        if variant is not None and index == 2:
            steps, precision = variant
            return newton_polar(matrix, steps, precision)
        return ORIGINAL_CQR(
            matrix, ridge=ridge, gram_precision=gram_precision
        )

    sub._rankdef_cqr128 = wrapper
    try:
        yield state
    finally:
        sub._rankdef_cqr128 = ORIGINAL_CQR


def matrix_for(rotation: int | None):
    declared = (
        DECLARED_SEED if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        640, 512, 0, benchmark_input_seed(declared), "rankdef"
    )


@torch.no_grad()
def run_parent(matrix: torch.Tensor, variant, audit=False):
    exact_batches = []

    def eigh_wrapper(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (512, 512):
            exact_batches.append(int(value.shape[0]))
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = eigh_wrapper
    try:
        with patched(variant) as state:
            output = sub.custom_kernel(matrix)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, state["calls"], exact_batches


def elapsed(fn):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = fn()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(matrix, variant, pairs=16):
    base = lambda: run_parent(matrix, None)[0]
    trial = lambda: run_parent(matrix, variant)[0]
    for fn in (base, trial, trial, base):
        del_fn = fn()
        del del_fn
    torch.cuda.synchronize()
    bs, cs, savings = [], [], []
    for index in range(pairs):
        order = (("base", base), ("candidate", trial))
        if index & 1:
            order = tuple(reversed(order))
        row = {label: elapsed(fn) for label, fn in order}
        bs.append(row["base"])
        cs.append(row["candidate"])
        savings.append(row["base"] - row["candidate"])
    return {
        "pairs": pairs,
        "base_median_ms": statistics.median(bs),
        "candidate_median_ms": statistics.median(cs),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "base_samples_ms": bs,
        "candidate_samples_ms": cs,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    variants = ((1, "high"), (2, "high"), (1, "highest"), (2, "highest"))
    matrices = [(None, matrix_for(None))]
    matrices.extend((rotation, matrix_for(rotation)) for rotation in ROTATIONS)
    result = {
        "experiment": "E873 rankdef final CQR128 -> Newton polar",
        "source_hash": observed,
        "variants": {},
    }
    for variant in variants:
        label = f"steps{variant[0]}_{variant[1]}"
        rows = []
        safe = True
        for rotation, matrix in matrices:
            base, base_calls, base_exact = run_parent(matrix, None, True)
            base_check = check_implementation(matrix, base)
            error = None
            trial = None
            try:
                trial, trial_calls, trial_exact = run_parent(
                    matrix, variant, True
                )
                trial_check = check_implementation(matrix, trial)
                finite = bool(
                    torch.isfinite(trial[0]).all()
                    and torch.isfinite(trial[1]).all()
                )
            except Exception as exc:
                error = repr(exc)
                trial_calls, trial_exact = -1, []
                trial_check = (False, error)
                finite = False
            row = {
                "rotation": rotation,
                "baseline_check": base_check,
                "candidate_check": trial_check,
                "finite": finite,
                "baseline_cqr128_calls": base_calls,
                "candidate_cqr128_calls": trial_calls,
                "baseline_exact_batches": base_exact,
                "candidate_exact_batches": trial_exact,
                "fallback_parity": base_exact == trial_exact,
                "error": error,
            }
            row["passed"] = bool(
                base_check[0] and trial_check[0] and finite
                and base_calls == trial_calls == 3
                and row["fallback_parity"]
            )
            safe &= row["passed"]
            rows.append(row)
            print(
                f"{label} rotation={rotation} pass={row['passed']} "
                f"fallback={base_exact}/{trial_exact}", flush=True
            )
            del base
            if trial is not None:
                del trial
        entry = {"rotation_rows": rows, "safe": safe}
        if safe:
            entry["parent_timing"] = paired(matrices[0][1], variant)
            print(label, entry["parent_timing"], flush=True)
        result["variants"][label] = entry
    winners = []
    for label, entry in result["variants"].items():
        timing = entry.get("parent_timing")
        if (
            entry["safe"] and timing
            and timing["paired_saving_median_ms"] >= 0.30
            and timing["wins"] >= 12
        ):
            winners.append(label)
    result["promotion_gate"] = {
        "minimum_parent_saving_ms": 0.30,
        "minimum_wins": 12,
        "winners": winners,
    }
    result["decision"] = "PROMOTE" if winners else "NO_GO"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["promotion_gate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
