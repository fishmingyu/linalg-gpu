"""E1002b: broad, pre-guard robustness audit of E1002a minimax4.

Run with the frozen E994 directory before the repository on PYTHONPATH.
The audited guard exposes its existing three compressed scores and computes
research-only per-row hard residuals before exact fallback replacement.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
from pathlib import Path

import torch

from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1001b_dense2048_quintic6_robustness import parse_checker
import research.e1002a_dense2048_minimax_invsqrt as e1002a
import submission as sub


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e1002b_dense2048_mm4_broad_audit_e33fa851.json"
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh
ORIGINAL_GUARD = sub._guarded_large_eigh

STANDARD_ROTATIONS = (99173, 20260703)
EXTRA_ROTATIONS = (
    3, 42, 123, 1729, 271828, 314159, 8675309, 2, 7, 15, 99991, 104729,
)
SECRET_CASES = (
    (101, -24, 1),
    (211, -16, -1),
    (307, -8, 1),
    (401, -4, -1),
    (503, -2, 1),
    (601, 0, -1),
    (701, 2, 1),
    (809, 4, -1),
    (907, 8, 1),
    (1009, 12, -1),
    (2027, 16, 1),
    (4093, 24, -1),
)
ARMS = ("mm4", "mm4_newton", "original_cqr")


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


def scaled_secret(declared: int, exponent: int, sign: int) -> torch.Tensor:
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )
    return data.mul_(math.ldexp(float(sign), exponent)).contiguous()


@torch.no_grad()
def mm4_newton(value: torch.Tensor) -> torch.Tensor:
    result = e1002a.scheduled_invsqrt(value, "minimax4")
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        correction = result.mT @ result
        correction.mul_(-0.5)
        correction.diagonal(dim1=-2, dim2=-1).add_(1.5)
        return result @ correction
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def arm_patch(arm: str):
    if arm == "original_cqr":
        yield
        return
    calls = 0

    def cqr(value: torch.Tensor, **kwargs):
        nonlocal calls
        if value.shape[-2:] == (2048, 1024):
            index = calls
            calls += 1
            if index == 2:
                if arm == "mm4":
                    return e1002a.scheduled_invsqrt(value, "minimax4")
                if arm == "mm4_newton":
                    return mm4_newton(value)
        return ORIGINAL_CQR(value, **kwargs)

    sub.cholesky_orthonormalize = cqr
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR


@torch.no_grad()
def hard_metrics(data: torch.Tensor, vectors: torch.Tensor, values: torch.Tensor):
    n = data.shape[-1]
    eps_n = torch.finfo(torch.float32).eps * n
    a = data.double()
    q = vectors.double()
    lam = values.double()
    aq = a @ q
    ql = q * lam[:, None, :]
    scale = torch.linalg.matrix_norm(a, ord=1, dim=(-2, -1)).clamp_min(1.0e-30)
    eigen = torch.linalg.matrix_norm(
        aq - ql, ord=1, dim=(-2, -1)
    ) / (eps_n * scale)
    del aq
    eye = torch.eye(n, device=data.device, dtype=torch.float64).expand_as(a)
    gram = q.mT @ q
    orth = torch.linalg.matrix_norm(
        gram - eye, ord=1, dim=(-2, -1)
    ) / eps_n
    del gram, eye
    recon = ql @ q.mT
    reconstruction = torch.linalg.matrix_norm(
        recon - a, ord=1, dim=(-2, -1)
    ) / (eps_n * scale)
    finite = (
        torch.isfinite(eigen)
        & torch.isfinite(reconstruction)
        & torch.isfinite(orth)
    )
    sorted_ok = (
        (values[:, 1:] - values[:, :-1])
        >= -100.0 * eps_n * values.abs().amax(dim=1, keepdim=True).clamp_min(1.0)
    ).all(dim=1)
    return {
        "eigen_scaled": eigen.cpu().tolist(),
        "reconstruction_scaled": reconstruction.cpu().tolist(),
        "orthogonality_scaled": orth.cpu().tolist(),
        "finite": finite.cpu().tolist(),
        "sorted": sorted_ok.cpu().tolist(),
    }


def approximate_large(data: torch.Tensor):
    def orthogonalize_large(matrix: torch.Tensor, **kwargs):
        rank = matrix.shape[-1]
        if rank == 1024:
            return sub.cholesky_orthonormalize(
                matrix,
                gram_precision="high",
                check_cholesky_errors=False,
                **kwargs,
            )
        if rank == 512:
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return sub.spectral_split_eigh_2048(
        data,
        sign_iterations=3,
        range_iterations=8,
        reorthogonalize_every=4,
        lanczos_steps=3,
        split_levels=2,
        child_sign_iterations=5,
        child_range_iterations=8,
        child_lanczos_steps=3,
        child_boundary_width=0,
        boundary_width=0,
        newton_steps=1,
        rayleigh_values=False,
        low_precision_sign=True,
        asymmetric_high_iterations=1,
        asymmetric_direct_complement=False,
        asymmetric_normalize_high=False,
        orthogonalize_fn=orthogonalize_large,
        root_lanczos_stats_fn=sub._e931_fused_n2048_lanczos3,
        child_lanczos_stats_fn=sub._e940_fused_n1024_lanczos3,
        leaf_solver=sub._e503_large_dense_recursive512_leaf,
    )


AUDIT = None
ORTH_THRESHOLD = 0.001


@torch.no_grad()
def audited_guard(data: torch.Tensor, *, low_precision_sign: bool = True):
    global AUDIT
    exact = {"calls": 0, "rows": 0, "exception": False}
    try:
        vectors, values = approximate_large(data)
    except torch.linalg.LinAlgError:
        exact["calls"] = 1
        exact["rows"] = int(data.shape[0])
        exact["exception"] = True
        exact_values, exact_vectors = ORIGINAL_EIGH(data)
        AUDIT = {"activated": True, "exact": exact, "scores": None, "hard": None}
        return exact_vectors, exact_values

    _, n, _ = data.shape
    probes = sub._rademacher_probes(n, 16, data.device)
    source_probe = data @ probes
    compressed_vectors = vectors @ probes
    compressed_scaled_vectors = (vectors * values[:, None, :]) @ probes
    compressed_residual = data @ compressed_vectors - compressed_scaled_vectors
    eigen_score = (
        compressed_residual.square().sum(dim=1).sqrt().amax(dim=1)
        / source_probe.square().sum(dim=1).sqrt().amax(dim=1).clamp_min(1.0e-30)
    )
    orthogonality = (
        vectors.mT @ compressed_vectors - probes
    ).square().sum(dim=1).sqrt().amax(dim=1)
    split_centers = torch.tensor((n // 4, n // 2, 3 * n // 4), device=data.device)
    split_offsets = torch.arange(-2, 2, device=data.device)
    boundary_indices = (split_centers[:, None] + split_offsets[None, :]).reshape(-1)
    boundary_vectors = vectors.index_select(2, boundary_indices)
    boundary_values = values.index_select(1, boundary_indices)
    boundary_residual = data @ boundary_vectors - boundary_vectors * boundary_values[:, None, :]
    boundary_score = (
        boundary_residual.abs().sum(dim=1).amax(dim=1)
        / data.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    )
    pre_hard = hard_metrics(data, vectors, values)
    safe = (
        (eigen_score <= 0.025)
        & (orthogonality <= ORTH_THRESHOLD)
        & (boundary_score <= 0.03)
    )
    fallback = ~safe
    indices = torch.nonzero(fallback, as_tuple=False).flatten()
    if indices.numel():
        exact["calls"] = 1
        exact["rows"] = int(indices.numel())
        exact_values, exact_vectors = ORIGINAL_EIGH(data[fallback].contiguous())
        vectors = vectors.clone()
        values = values.clone()
        vectors[fallback] = exact_vectors
        values[fallback] = exact_values
    AUDIT = {
        "activated": True,
        "exact": exact,
        "scores": {
            "eigen_score": eigen_score.cpu().tolist(),
            "orthogonality": orthogonality.cpu().tolist(),
            "boundary_score": boundary_score.cpu().tolist(),
            "fallback": fallback.cpu().tolist(),
        },
        "hard": pre_hard,
    }
    return vectors, values


@torch.no_grad()
def run_arm(data: torch.Tensor, arm: str) -> dict:
    global AUDIT
    AUDIT = {"activated": False, "exact": {"calls": 0, "rows": 0}}
    outside_exact = {"calls": 0, "rows": 0}

    def counted_eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            outside_exact["calls"] += 1
            outside_exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    sub._guarded_large_eigh = audited_guard
    torch.linalg.eigh = counted_eigh
    try:
        with arm_patch(arm):
            output = sub.custom_kernel(data)
    finally:
        sub._guarded_large_eigh = ORIGINAL_GUARD
        torch.linalg.eigh = ORIGINAL_EIGH
    finite = bool(torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all())
    checker = parse_checker(check_implementation(data, output))
    row = {
        "arm": arm,
        "checker": checker,
        "finite": finite,
        "guard": AUDIT,
        "outside_exact_n2048": outside_exact,
    }
    del output
    return row


def checkpoint(result):
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


@torch.no_grad()
def main():
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"frozen source drift: {observed} at {sub.__file__}")
    result = {
        "experiment": "E1002b mm4 broad pre-guard audit",
        "source_sha256": observed,
        "loaded_submission": str(Path(sub.__file__).resolve()),
        "default_queue_only": True,
        "cases": [],
        "threshold_analysis": None,
    }
    cases = [("actual", "actual", {}, lambda: matrix_for())]
    cases += [
        (f"standard_rotation_{r}", "standard", {"rotation": r}, lambda r=r: matrix_for(r))
        for r in STANDARD_ROTATIONS
    ]
    cases += [
        (f"extra_rotation_{r}", "extra", {"rotation": r}, lambda r=r: matrix_for(r))
        for r in EXTRA_ROTATIONS
    ]
    cases += [
        (
            f"secret_{seed}_{sign:+d}x2^{exponent}",
            "secret",
            {"declared_seed": seed, "actual_seed": benchmark_input_seed(seed),
             "scale_power_of_two": exponent, "scale_sign": sign},
            lambda seed=seed, exponent=exponent, sign=sign: scaled_secret(seed, exponent, sign),
        )
        for seed, exponent, sign in SECRET_CASES
    ]
    cases += [
        (
            f"seed143_scale_2^{exponent}",
            "scale_sweep",
            {"declared_seed": 101, "actual_seed": 143, "scale_power_of_two": exponent},
            lambda exponent=exponent: scaled_secret(101, exponent, 1),
        )
        for exponent in range(-16, -26, -1)
    ]

    for label, group, metadata, factory in cases:
        data = factory()
        case = {"label": label, "group": group, **metadata, "arms": []}
        for arm in ARMS:
            row = run_arm(data, arm)
            case["arms"].append(row)
            guard = row["guard"]
            print(
                label, arm, "pass", row["checker"]["passed"],
                "exact", guard["exact"] if guard["activated"] else row["outside_exact_n2048"],
                flush=True,
            )
        result["cases"].append(case)
        del data
        torch.cuda.empty_cache()
        checkpoint(result)

    analysis = {}
    for arm in ("mm4", "mm4_newton"):
        protected = []
        bad_uncovered = []
        all_rows = []
        for case in result["cases"]:
            row = next(value for value in case["arms"] if value["arm"] == arm)
            guard = row["guard"]
            if not guard["activated"] or guard["scores"] is None:
                continue
            for index, orth_score in enumerate(guard["scores"]["orthogonality"]):
                hard = guard["hard"]
                hard_bad = (
                    not hard["finite"][index]
                    or not hard["sorted"][index]
                    or hard["eigen_scaled"][index] > 200.0
                    or hard["reconstruction_scaled"][index] > 400.0
                    or hard["orthogonality_scaled"][index] > 100.0
                )
                other_guard_bad = (
                    guard["scores"]["eigen_score"][index] > 0.025
                    or guard["scores"]["boundary_score"][index] > 0.03
                )
                item = {
                    "case": case["label"], "group": case["group"], "row": index,
                    "orthogonality_score": orth_score,
                    "hard_bad": hard_bad,
                    "other_guard_bad": other_guard_bad,
                    "hard_orthogonality_scaled": hard["orthogonality_scaled"][index],
                }
                all_rows.append(item)
                if case["group"] in ("actual", "standard") and not hard_bad and not other_guard_bad:
                    protected.append(item)
                if hard_bad and not other_guard_bad:
                    bad_uncovered.append(item)
        protected_max = max((x["orthogonality_score"] for x in protected), default=None)
        bad_min = min((x["orthogonality_score"] for x in bad_uncovered), default=None)
        separable = bool(
            protected_max is not None and bad_min is not None and protected_max < bad_min
        )
        proposed = (protected_max + bad_min) * 0.5 if separable else None
        analysis[arm] = {
            "protected_max_orthogonality_score": protected_max,
            "bad_uncovered_min_orthogonality_score": bad_min,
            "separable": separable,
            "proposed_threshold": proposed,
            "bad_uncovered": bad_uncovered,
            "protected_at_max": [x for x in protected if x["orthogonality_score"] == protected_max],
        }
    result["threshold_analysis"] = analysis
    checkpoint(result)
    print(json.dumps(analysis, indent=2), flush=True)


if __name__ == "__main__":
    main()
