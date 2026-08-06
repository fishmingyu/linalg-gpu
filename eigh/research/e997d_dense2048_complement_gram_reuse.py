"""E997d: reuse the dense2048 direct-complement bottom block as its Gram.

For an orthonormal low basis Q and trailing coordinate frame E2,

    H = (I - Q Q.T) E2 = E2 - Q Q_bottom.T

satisfies H.T H = E2.T H = H_bottom.  Production already constructs H by
the expression on the right, but then forms H.T@H from scratch before the
third root CQR.  This prototype crosses that operator boundary and reuses the
bottom 1024x1024 block as the Gram seed.  Cholesky, ridge, and the owned right
solve are unchanged.

Research-only, default CUDA queue, no custom streams or CUDA timing events.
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
OUTPUT = ROOT / "results/e997d_dense2048_complement_gram_reuse_e33fa851.json"
DECLARED = 224466
ROTATIONS = (17, 5907)
VARIANTS = ("bottom_lower", "bottom_sym")
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED if rotation is None else _combine(DECLARED, rotation)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def analytic_high_cqr(value: torch.Tensor, variant: str, **kwargs):
    if int(kwargs.get("passes", 2)) != 1:
        raise ValueError("analytic complement Gram expects one CQR pass")
    bottom = value[:, 1024:, :]
    if variant == "bottom_lower":
        # POTRF consumes the lower triangle.  H_bottom is symmetric in exact
        # arithmetic, so copying it is sufficient and avoids a symmetrization.
        gram = bottom.contiguous()
    elif variant == "bottom_sym":
        gram = ((bottom + bottom.mT) * 0.5).contiguous()
    else:
        raise ValueError(variant)
    ridge = float(kwargs.get("ridge", 1.0e-5))
    diagonal_scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge * diagonal_scale[:, None])
    if kwargs.get("check_cholesky_errors", True):
        lower = torch.linalg.cholesky(gram)
    else:
        lower = torch.linalg.cholesky_ex(
            gram, check_errors=False
        )[0]
    return sub.block_inverse_triangular_solve(
        value,
        lower,
        precision=kwargs.get("inverse_precision", "highest"),
    )


@contextlib.contextmanager
def patched(variant: str):
    if variant == "production":
        yield
        return
    root_calls = 0

    def cqr(value: torch.Tensor, **kwargs):
        nonlocal root_calls
        if value.shape[-2:] == (2048, 1024):
            index = root_calls
            root_calls += 1
            if index == 2 and variant != "production":
                return analytic_high_cqr(value, variant, **kwargs)
        return ORIGINAL_CQR(value, **kwargs)

    sub.cholesky_orthonormalize = cqr
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR


@torch.no_grad()
def call(data: torch.Tensor, variant: str, *, audit: bool = False):
    exact = {"calls": 0, "rows": 0}

    def eigh(value: torch.Tensor, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = eigh
    try:
        with patched(variant):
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


def synchronized_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def paired_stage(value, kwargs, variant: str, pairs: int = 16) -> dict:
    functions = {
        "production": lambda: ORIGINAL_CQR(value, **kwargs),
        "candidate": lambda: analytic_high_cqr(value, variant, **kwargs),
    }
    for label in ("production", "candidate", "candidate", "production"):
        output = functions[label]()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for label in order:
            row[label] = synchronized_ms(functions[label])
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def diagnostics(value: torch.Tensor, variant: str) -> dict:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    exact = value.mT @ value
    torch.set_float32_matmul_precision(previous)
    bottom = value[:, 1024:, :]
    approximate = bottom if variant == "bottom_lower" else (bottom + bottom.mT) * 0.5
    lower_error = torch.tril(approximate - exact)
    relative = lower_error.norm(dim=(-2, -1)) / torch.tril(exact).norm(
        dim=(-2, -1)
    ).clamp_min(1.0e-30)
    exact_values = torch.linalg.eigvalsh(exact)
    approx_values = torch.linalg.eigvalsh(
        (approximate + approximate.mT) * 0.5
    )
    return {
        "lower_triangle_relative_fro_max": float(relative.max()),
        "exact_eigen_min": float(exact_values[:, 0].min()),
        "exact_eigen_max": float(exact_values[:, -1].max()),
        "approx_eigen_min": float(approx_values[:, 0].min()),
        "approx_eigen_max": float(approx_values[:, -1].max()),
    }


def parent_elapsed(data: torch.Tensor, variant: str):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output, exact = call(data, variant, audit=True)
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value, exact


def paired_parent(data: torch.Tensor, variant: str, pairs: int = 20) -> dict:
    for name in ("production", variant, variant, "production"):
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
            name = "production" if label == "production" else variant
            value, exact = parent_elapsed(data, name)
            row[label] = value
            samples[label].append(value)
            if label == "candidate":
                fallback_rows.append(exact["rows"])
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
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
        "experiment": "E997d dense2048 direct-complement Gram reuse",
        "source_sha256": observed,
        "default_queue_only": True,
        "prior_condition_evolution": {
            "source": "results/e997c_dense2048_root_inverse_apply_e33fa851.json",
            "ridged_gram_condition_max": [108194.25, 611.51, 329.50],
        },
        "baseline": {
            "checker": list(check_implementation(actual, baseline)),
            "exact_n2048": baseline_exact,
        },
        "screen": {},
        "selected": None,
        "parent_timing": None,
        "rotations": [],
        "decision": "NO_GO",
    }
    del baseline

    survivors = []
    for variant in VARIANTS:
        print("stage", variant, flush=True)
        row = {
            "diagnostics": diagnostics(high, variant),
            "timing": paired_stage(high, kwargs, variant),
        }
        output, exact = call(actual, variant, audit=True)
        row["actual_checker"] = list(check_implementation(actual, output))
        row["actual_exact_n2048"] = exact
        del output
        row["safe"] = bool(row["actual_checker"][0] and exact["rows"] == 0)
        result["screen"][variant] = row
        if row["safe"] and row["timing"]["paired_saving_median_ms"] >= 0.5:
            survivors.append(variant)
        print(variant, row, flush=True)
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
        result["parent_timing"] = paired_parent(actual, selected, 20)
        print("parent", result["parent_timing"], flush=True)
        timing = result["parent_timing"]
        safe = bool(
            timing["paired_saving_median_ms"] >= 0.5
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
