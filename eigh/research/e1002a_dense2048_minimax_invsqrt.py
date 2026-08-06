"""E1002a: fewer-GEMM inverse square root on dense2048's third root CQR.

The E997e six-step quintic uses 24 square GEMMs.  This experiment evaluates
iteration-dependent quadratic correction factors whose coefficients were
optimized on the measured scaled spectral interval [0.003, 1].  Four factors
need 16 square GEMMs while preserving the exact fixed point and first-order
error cancellation of inverse-square-root Newton iterations.

Research-only, source locked to E994, default CUDA queue, no streams/events.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e1002a_dense2048_minimax_invsqrt_e33fa851.json"
DECLARED = 224466
ROTATIONS = (17, 5907)
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh

# (initial Z^2 scale, iteration-dependent E^2 coefficients).  Every factor is
# I + E/2 + beta*E^2, hence each step costs four square GEMMs in the direct
# implementation.  Values came from a dense-grid minimax search over the
# source-locked checkpoint's approximate scaled interval [0.003, 1].
SCHEDULES = {
    "minimax3": (
        1.33675940,
        (1.44221559, 1.31831981, 0.92325301),
        0.09754830,
    ),
    "minimax4": (
        1.33634625,
        (1.44951506, 1.35477029, 1.01066908, 0.34224671),
        0.00012562,
    ),
    "minimax5": (
        1.32627528,
        (1.44240730, 1.34940887, 1.01447565, 0.33953905, 0.37504871),
        3.6e-13,
    ),
    "standard5_scaled2": (2.0, (0.375,) * 5, 0.0507),
    "standard6": (1.0, (0.375,) * 6, 0.00664),
}


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED if rotation is None else _combine(DECLARED, rotation)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def scheduled_invsqrt(value: torch.Tensor, schedule: str) -> torch.Tensor:
    initial_square, coefficients, _ = SCHEDULES[schedule]
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = value.mT @ value
        rank = gram.shape[-1]
        identity = torch.eye(
            rank, device=value.device, dtype=value.dtype
        ).expand(value.shape[0], -1, -1)
        alpha = 2.05 * gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        scaled = gram / alpha[:, :, None]
        inverse_root = identity.clone().mul_(initial_square**0.5)
        for coefficient in coefficients:
            error = identity - inverse_root @ (scaled @ inverse_root)
            factor = identity + 0.5 * error + coefficient * (error @ error)
            inverse_root = inverse_root @ factor
            inverse_root = (inverse_root + inverse_root.mT) * 0.5
        inverse_root /= alpha.sqrt()[:, :, None]
        return value @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(schedule: str):
    if schedule == "production":
        yield
        return
    root_calls = 0

    def cqr(value: torch.Tensor, **kwargs):
        nonlocal root_calls
        if value.shape[-2:] == (2048, 1024):
            index = root_calls
            root_calls += 1
            if index == 2:
                return scheduled_invsqrt(value, schedule)
        return ORIGINAL_CQR(value, **kwargs)

    sub.cholesky_orthonormalize = cqr
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR


@torch.no_grad()
def call(data: torch.Tensor, schedule: str, *, audit: bool = False):
    exact = {"calls": 0, "rows": 0}

    def eigh(value: torch.Tensor, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = eigh
    try:
        with patched(schedule):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


@torch.no_grad()
def capture_high(data: torch.Tensor):
    root_calls = 0
    captured = None
    captured_kwargs = None

    def cqr(value: torch.Tensor, **kwargs):
        nonlocal root_calls, captured, captured_kwargs
        if value.shape[-2:] == (2048, 1024):
            index = root_calls
            root_calls += 1
            if index == 2:
                captured = value.detach().clone()
                captured_kwargs = dict(kwargs)
        return ORIGINAL_CQR(value, **kwargs)

    sub.cholesky_orthonormalize = cqr
    try:
        output, exact = call(data, "production", audit=True)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
    if captured is None:
        raise RuntimeError("third root CQR was not captured")
    return output, exact, captured, captured_kwargs


@torch.no_grad()
def spectrum(value: torch.Tensor) -> dict:
    # Eight 1024-square FP64 eigensolves are research-only and give a reliable
    # interval despite the source Gram being formed in TF32 during timing.
    gram = value.to(torch.float64).mT @ value.to(torch.float64)
    alpha = 2.05 * gram.diagonal(dim1=-2, dim2=-1).mean(
        dim=-1, keepdim=True
    )
    eigenvalues = torch.linalg.eigvalsh(gram / alpha[:, :, None])
    return {
        "scaled_lambda_min": float(eigenvalues[:, 0].min()),
        "scaled_lambda_min_median": float(eigenvalues[:, 0].median()),
        "scaled_lambda_max": float(eigenvalues[:, -1].max()),
        "scaled_lambda_max_median": float(eigenvalues[:, -1].median()),
        "condition_max": float(
            (eigenvalues[:, -1] / eigenvalues[:, 0]).max()
        ),
    }


def synchronized_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


def paired_stage(value, kwargs, schedule: str, pairs: int = 12) -> dict:
    functions = {
        "e997e_quintic6": lambda: scheduled_invsqrt(value, "standard6"),
        "candidate": lambda: scheduled_invsqrt(value, schedule),
    }
    for label in (
        "e997e_quintic6", "candidate", "candidate", "e997e_quintic6"
    ):
        output = functions[label]()
        del output
    torch.cuda.synchronize()
    samples = {"e997e_quintic6": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = ("e997e_quintic6", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for label in order:
            row[label] = synchronized_ms(functions[label])
            samples[label].append(row[label])
        savings.append(row["e997e_quintic6"] - row["candidate"])
    return {
        "pairs": pairs,
        "reference_median_ms": statistics.median(
            samples["e997e_quintic6"]
        ),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def quality(value: torch.Tensor, schedule: str) -> dict:
    result = scheduled_invsqrt(value, schedule)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        gram = result.mT @ result
    finally:
        torch.set_float32_matmul_precision(previous)
    identity = torch.eye(1024, device=value.device).expand(
        value.shape[0], -1, -1
    )
    error = gram - identity
    return {
        "finite": bool(torch.isfinite(result).all().item()),
        "orth_scaled_fro_max": float(
            (error.norm(dim=(-2, -1)) / 1024**0.5).max()
        ),
        "orth_max_abs": float(error.abs().max()),
    }


def parent_elapsed(data: torch.Tensor, schedule: str):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output, exact = call(data, schedule, audit=True)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed, exact


def paired_parent(data: torch.Tensor, schedule: str, pairs: int = 20) -> dict:
    for name in ("production", schedule, schedule, "production"):
        output, _ = call(data, name)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings, fallback_rows = [], []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for label in order:
            name = "production" if label == "production" else schedule
            elapsed, exact = parent_elapsed(data, name)
            row[label] = elapsed
            samples[label].append(elapsed)
            if label == "candidate":
                fallback_rows.append(exact["rows"])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "candidate_fallback_rows": fallback_rows,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    actual = matrix_for()
    baseline, baseline_exact, high, kwargs = capture_high(actual)
    result = {
        "experiment": "E1002a dense2048 minimax inverse sqrt",
        "source_sha256": observed,
        "default_queue_only": True,
        "gemm_model": {
            name: {
                "iterations": len(spec[1]),
                "square_gemms": 4 * len(spec[1]),
                "scalar_worst_residual_model": spec[2],
            }
            for name, spec in SCHEDULES.items()
        },
        "baseline": {
            "checker": list(check_implementation(actual, baseline)),
            "exact_n2048": baseline_exact,
        },
        "scaled_spectrum": spectrum(high),
        "screen": {},
        "selected": None,
        "selected_actual": None,
        "parent_timing": None,
        "rotations": [],
        "decision": "NO_GO",
    }
    del baseline
    survivors = []
    for schedule in (
        "minimax3", "minimax4", "minimax5", "standard5_scaled2"
    ):
        print("screen", schedule, flush=True)
        row = {
            "quality": quality(high, schedule),
            "timing": paired_stage(high, kwargs, schedule),
        }
        result["screen"][schedule] = row
        safe_stage = bool(
            row["quality"]["finite"]
            and row["quality"]["orth_scaled_fro_max"] <= 0.02
            and row["timing"]["paired_saving_median_ms"] >= 0.35
            and row["timing"]["wins"] >= 10
        )
        row["stage_survivor"] = safe_stage
        if safe_stage:
            output, exact = call(actual, schedule, audit=True)
            row["actual_checker"] = list(check_implementation(actual, output))
            row["actual_exact_n2048"] = exact
            row["actual_safe"] = bool(
                row["actual_checker"][0] and exact["rows"] == 0
            )
            if row["actual_safe"]:
                survivors.append(schedule)
            del output
        print(schedule, row, flush=True)
    del high
    torch.cuda.empty_cache()

    if survivors:
        selected = max(
            survivors,
            key=lambda name: result["screen"][name]["timing"][
                "paired_saving_median_ms"
            ],
        )
        result["selected"] = selected
        result["selected_actual"] = {
            "checker": result["screen"][selected]["actual_checker"],
            "exact_n2048": result["screen"][selected]["actual_exact_n2048"],
        }
        result["parent_timing"] = paired_parent(actual, selected, 20)
        print("parent", selected, result["parent_timing"], flush=True)
        timing = result["parent_timing"]
        safe = bool(
            timing["paired_saving_median_ms"] >= 0.3
            and timing["wins"] >= 15
            and not any(timing["candidate_fallback_rows"])
        )
        if safe:
            for rotation in ROTATIONS:
                print("rotation", rotation, flush=True)
                data = matrix_for(rotation)
                output, exact = call(data, selected, audit=True)
                checked = list(check_implementation(data, output))
                row = {
                    "rotation": rotation,
                    "checker": checked,
                    "exact_n2048": exact,
                    "passed": bool(checked[0] and exact["rows"] == 0),
                }
                result["rotations"].append(row)
                print(row, flush=True)
                del output, data
                safe &= row["passed"]
                if not safe:
                    break
        if safe and len(result["rotations"]) == len(ROTATIONS):
            result["decision"] = "PROMOTE"

    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("decision", result["decision"], "output", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
