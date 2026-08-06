"""E1374: move pooled mixed512's full512 Newton into smaller orthogonal blocks."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e995c_mixed512_adaptive_rank312 as route
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1374_mixed512_block_newton.json"
ORIGINAL = sub.mixed_dense_fast
MODES = (
    "none",
    "rotation_high",
    "top_high",
    "top_highest",
    "blocks_high",
    "blocks_highest",
    "blockgs_high",
    "blockgs_highest",
    "blockgs_tophighest",
    "blockgs_crosshighest",
    "blockgs_tailhighest",
    "blockgs_crossgramhighest",
    "blockgs_crossapplyhighest",
    "blockgs_tailgramhighest",
    "blockgs_tailapplyhighest",
    "blockgs_high_norm",
    "blockgs_high_cross2",
)
ROTATIONS = (3, 17, 42, 123, 1729, 5907, 99173, 20260703)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def newton(vectors: torch.Tensor, precision: str):
    torch.set_float32_matmul_precision(precision)
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    return vectors @ gram


@torch.no_grad()
def newton_split(vectors: torch.Tensor, gram_precision: str, apply_precision: str):
    torch.set_float32_matmul_precision(gram_precision)
    gram = vectors.mT @ vectors
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    torch.set_float32_matmul_precision(apply_precision)
    return vectors @ gram


@torch.no_grad()
def candidate(data: torch.Tensor, *, mode: str, hybrid_solver=None):
    del hybrid_solver
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        rank = 320
        basis = sub.normalize_columns_(data @ data[:, :, :rank])
        complete = sub.mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        top = complete[:, :, :rank]
        tail = complete[:, :, rank:]
        projected = top.mT @ data @ top
        rotation, top_values = sub.owned_eigh_n320(projected)
        precision = "highest" if mode.endswith("highest") else "high"
        if mode.startswith("rotation"):
            rotation = newton(rotation, precision)
            torch.set_float32_matmul_precision("high")
        top = top @ rotation
        if mode.startswith("blockgs"):
            top_precision = (
                "highest"
                if mode in ("blockgs_highest", "blockgs_tophighest")
                else "high"
            )
            cross_precision = (
                "highest"
                if mode in ("blockgs_highest", "blockgs_crosshighest")
                else "high"
            )
            tail_precision = (
                "highest"
                if mode in ("blockgs_highest", "blockgs_tailhighest")
                else "high"
            )
            top = newton(top, top_precision)
            cross_gram_precision = (
                "highest" if mode == "blockgs_crossgramhighest" else cross_precision
            )
            cross_apply_precision = (
                "highest" if mode == "blockgs_crossapplyhighest" else cross_precision
            )
            torch.set_float32_matmul_precision(cross_gram_precision)
            cross = top.mT @ tail
            torch.set_float32_matmul_precision(cross_apply_precision)
            tail = tail - top @ cross
            tail_gram_precision = (
                "highest" if mode == "blockgs_tailgramhighest" else tail_precision
            )
            tail_apply_precision = (
                "highest" if mode == "blockgs_tailapplyhighest" else tail_precision
            )
            tail = newton_split(tail, tail_gram_precision, tail_apply_precision)
            if mode == "blockgs_high_cross2":
                torch.set_float32_matmul_precision("high")
                cross = top.mT @ tail
                tail = tail - top @ cross
            torch.set_float32_matmul_precision("high")
        elif mode.startswith("top") or mode.startswith("blocks"):
            top = newton(top, precision)
            if mode.startswith("blocks"):
                tail = newton(tail, precision)
            torch.set_float32_matmul_precision("high")
        vectors, values = sub._e159_dense512_merge(top, tail, top_values)
        if mode == "blockgs_high_norm":
            vectors = sub.normalize_columns_(vectors)
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(mode: str | None):
    if mode is None:
        sub.mixed_dense_fast = ORIGINAL
    else:
        sub.mixed_dense_fast = (
            lambda data, *, hybrid_solver=None: candidate(
                data, mode=mode, hybrid_solver=hybrid_solver
            )
        )
    try:
        yield
    finally:
        sub.mixed_dense_fast = ORIGINAL


@torch.no_grad()
def parent(data, mode: str | None):
    with patched(mode):
        return sub.custom_kernel(data)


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


def paired(production, candidate_fn, pairs):
    production()
    candidate_fn()
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for pair in range(pairs):
        order = (production, candidate_fn) if not pair & 1 else (candidate_fn, production)
        row = {function: elapsed(function) for function in order}
        base.append(row[production])
        trial.append(row[candidate_fn])
        savings.append(row[production] - row[candidate_fn])
    return {
        "production_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "paired_saving_mean_ms": statistics.fmean(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_ms": base,
        "candidate_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    actual = route.mixed()
    unified = route.capture_unified(actual)
    baseline_output = ORIGINAL(unified)
    result = {
        "experiment": "E1374 mixed512 block-owned Newton",
        "submission_sha256": EXPECTED,
        "unified_shape": list(unified.shape),
        "baseline_checker": list(check_implementation(unified, baseline_output)),
        "variants": {},
    }
    del baseline_output
    passing = []
    for mode in MODES:
        output = candidate(unified, mode=mode)
        checker = list(check_implementation(unified, output))
        finite = bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
        row = {"checker": checker, "finite": finite}
        if checker[0] and finite:
            row["stage_timing"] = paired(
                lambda: ORIGINAL(unified),
                lambda mode=mode: candidate(unified, mode=mode),
                20,
            )
            passing.append(mode)
        result["variants"][mode] = row
        print(mode, json.dumps(row), flush=True)
        del output
    best = None
    if passing:
        best = max(
            passing,
            key=lambda mode: result["variants"][mode]["stage_timing"][
                "paired_saving_median_ms"
            ],
        )
        result["best_stage"] = best
        result["parent_timing"] = paired(
            lambda: parent(actual, None),
            lambda: parent(actual, best),
            24,
        )
        result["rotations"] = []
        if result["parent_timing"]["paired_saving_median_ms"] > 0.10:
            for rotation in ROTATIONS:
                data = route.mixed(rotation)
                output = parent(data, best)
                checker = list(check_implementation(data, output))
                row = {"rotation": rotation, "checker": checker}
                result["rotations"].append(row)
                print("rotation", rotation, checker, flush=True)
                del output, data
                if not checker[0]:
                    break
    else:
        result["best_stage"] = None
        result["parent_timing"] = None
        result["rotations"] = []
    result["decision"] = (
        "ADVANCE"
        if best is not None
        and result["parent_timing"]["paired_saving_median_ms"] >= 0.15
        and result["parent_timing"]["wins"] >= 18
        and len(result["rotations"]) == len(ROTATIONS)
        and all(row["checker"][0] for row in result["rotations"])
        else "NO_GO"
    )
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "best_stage": result["best_stage"],
        "parent_timing": result["parent_timing"],
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
