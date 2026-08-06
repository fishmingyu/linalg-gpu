"""E997c: dense2048 root-CQR evolution and inverse-plus-GEMM ownership.

The production rank-1024 right solve applies four dependent 256-column
panels directly to the 2048-row range basis.  This research prototype forms
L^-T once by applying the same owned solve to I_1024, then applies that
inverse to the tall basis with one GEMM.  The algebra is unchanged; only the
ownership and scheduling of the triangular application changes.

Research-only.  ``submission.py`` is source locked and never modified.
Timing uses the default CUDA queue and host synchronization, with no custom
stream or CUDA timing events.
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
OUTPUT = ROOT / "results/e997c_dense2048_root_inverse_apply_e33fa851.json"
DECLARED = 224466
ROTATIONS = (17, 5907)
ORIGINAL_BLOCK_SOLVE = sub.block_inverse_triangular_solve
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_OWNED = sub._owned_right_solve1024
VARIANTS = (
    "inverse_high",
    "inverse_highest",
    "library_high",
    "library_highest",
)


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED if rotation is None else _combine(DECLARED, rotation)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


def inverse_apply(
    matrix: torch.Tensor, lower: torch.Tensor, variant: str
) -> torch.Tensor:
    batch, _, rank = matrix.shape
    eye = torch.eye(
        rank, device=matrix.device, dtype=matrix.dtype
    ).expand(batch, -1, -1).contiguous()
    # ORIGINAL_OWNED(I, L) = L^-T.  Its work has half the row count of
    # ORIGINAL_OWNED(matrix, L), and the tall application is one regular GEMM.
    method, precision = variant.split("_", 1)
    if method == "inverse":
        inverse_t = ORIGINAL_OWNED(eye, lower)
    elif method == "library":
        inverse_t = torch.linalg.solve_triangular(
            lower, eye, upper=False
        ).mT
    else:
        raise ValueError(variant)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    try:
        return matrix @ inverse_t
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(variant: str):
    if variant == "production":
        yield
        return

    def solve(
        matrix: torch.Tensor,
        lower: torch.Tensor,
        *,
        precision: str = "highest",
    ) -> torch.Tensor:
        if matrix.shape[-2:] == (2048, 1024):
            return inverse_apply(matrix, lower, variant_override)
        return ORIGINAL_BLOCK_SOLVE(matrix, lower, precision=precision)

    variant_override = variant
    sub.block_inverse_triangular_solve = solve
    try:
        yield
    finally:
        sub.block_inverse_triangular_solve = ORIGINAL_BLOCK_SOLVE


@torch.no_grad()
def call(
    data: torch.Tensor, variant: str, *, audit: bool = False
) -> tuple[tuple[torch.Tensor, torch.Tensor], dict]:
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
def capture_root_inputs(data: torch.Tensor):
    captures: list[tuple[torch.Tensor, dict]] = []

    def cqr(value: torch.Tensor, **kwargs):
        if value.shape[-2:] == (2048, 1024):
            captures.append((value.detach().clone(), dict(kwargs)))
        return ORIGINAL_CQR(value, **kwargs)

    sub.cholesky_orthonormalize = cqr
    try:
        output, exact = call(data, "production", audit=True)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
    return output, exact, captures


@torch.no_grad()
def factor_for(value: torch.Tensor, kwargs: dict):
    gram_precision = kwargs.get("gram_precision", "highest")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = value.mT @ value
    torch.set_float32_matmul_precision(previous)
    ridge = float(kwargs.get("ridge", 1.0e-5))
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge * scale[:, None])
    lower = torch.linalg.cholesky_ex(gram, check_errors=False)[0]
    return gram, lower


def synchronized_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


def interleaved_stage(value, lower, variant: str, pairs: int = 16) -> dict:
    functions = {
        "production": lambda: ORIGINAL_OWNED(value, lower),
        "candidate": lambda: inverse_apply(value, lower, variant),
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
def stage_diagnostics(value, gram, lower, variant: str) -> dict:
    identity = torch.eye(1024, device=value.device).expand(
        value.shape[0], -1, -1
    )
    eigenvalues = torch.linalg.eigvalsh(gram)
    baseline = ORIGINAL_OWNED(value, lower)
    candidate = inverse_apply(value, lower, variant)

    def quality(result: torch.Tensor) -> dict:
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        result_gram = result.mT @ result
        residual = result @ lower.mT - value
        torch.set_float32_matmul_precision(previous)
        return {
            "orth_scaled_fro_max": float(
                ((result_gram - identity).norm(dim=(-2, -1)) / 1024**0.5).max()
            ),
            "solve_relative_fro_max": float(
                (residual.norm(dim=(-2, -1)) /
                 value.norm(dim=(-2, -1)).clamp_min(1.0e-30)).max()
            ),
        }

    difference = (candidate - baseline).norm(dim=(-2, -1))
    reference = baseline.norm(dim=(-2, -1)).clamp_min(1.0e-30)
    return {
        "ridged_gram_eigen_min": float(eigenvalues[:, 0].min()),
        "ridged_gram_eigen_max": float(eigenvalues[:, -1].max()),
        "ridged_gram_condition_max": float(
            (eigenvalues[:, -1] / eigenvalues[:, 0]).max()
        ),
        "input_diag_min": float(gram.diagonal(dim1=-2, dim2=-1).min()),
        "input_diag_max": float(gram.diagonal(dim1=-2, dim2=-1).max()),
        "candidate_vs_production_relative_fro_max": float(
            (difference / reference).max()
        ),
        "production": quality(baseline),
        "candidate": quality(candidate),
    }


def parent_elapsed(data: torch.Tensor, variant: str) -> tuple[float, dict]:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output, exact = call(data, variant, audit=True)
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed, exact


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
    baseline, baseline_exact, captures = capture_root_inputs(actual)
    if len(captures) != 3:
        raise RuntimeError(f"expected three root CQRs, observed {len(captures)}")

    result = {
        "experiment": "E997c dense2048 root inverse-plus-GEMM CQR",
        "source_sha256": observed,
        "default_queue_only": True,
        "baseline": {
            "checker": list(check_implementation(actual, baseline)),
            "exact_n2048": baseline_exact,
        },
        "stages": [],
        "projected_stage_saving_ms": {},
        "actual": {},
        "parent_timing": None,
        "rotations": [],
        "decision": "NO_GO",
    }
    del baseline

    projected = {variant: 0.0 for variant in VARIANTS}
    for index, (value, kwargs) in enumerate(captures):
        print(f"stage {index}: factor and condition", flush=True)
        gram, lower = factor_for(value, kwargs)
        row = {"index": index, "cqr_kwargs": kwargs, "variants": {}}
        for variant in VARIANTS:
            print(f"stage {index}: {variant}", flush=True)
            diagnostics = stage_diagnostics(value, gram, lower, variant)
            timing = interleaved_stage(value, lower, variant)
            projected[variant] += timing["paired_saving_median_ms"]
            row["variants"][variant] = {
                "diagnostics": diagnostics,
                "timing": timing,
            }
        result["stages"].append(row)
        del gram, lower

    result["projected_stage_saving_ms"] = projected
    del captures
    torch.cuda.empty_cache()

    selected = max(projected, key=projected.get)
    result["selected"] = selected
    print("projected", projected, "selected", selected, flush=True)
    if projected[selected] >= 0.5:
        production, production_exact = call(actual, "production", audit=True)
        candidate, candidate_exact = call(actual, selected, audit=True)
        production_check = list(check_implementation(actual, production))
        candidate_check = list(check_implementation(actual, candidate))
        result["actual"] = {
            "production_checker": production_check,
            "candidate_checker": candidate_check,
            "production_exact_n2048": production_exact,
            "candidate_exact_n2048": candidate_exact,
        }
        del production, candidate
        safe = bool(
            production_check[0]
            and candidate_check[0]
            and candidate_exact["rows"] <= production_exact["rows"]
        )
        print("actual", result["actual"], flush=True)
        if safe:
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
                del output, data
                print(row, flush=True)
                safe &= row["passed"]
                if not safe:
                    break
        if safe and len(result["rotations"]) == len(ROTATIONS):
            result["decision"] = "PROMOTE"

    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("decision", result["decision"], "output", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
