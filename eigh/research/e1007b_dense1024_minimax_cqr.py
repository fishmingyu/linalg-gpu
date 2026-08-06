"""Replace dense1024's sole root CQR512 with an interval minimax inverse root.

The callsite was measured on the scored input at a scaled Gram interval of
roughly [3.8e-6, 0.923].  The enclosing dense1024 route later performs a
complete QR and an authoritative output certificate, so this experiment
screens seven- and eight-factor tensor-core inverse square roots before a
complete-parent and rotation gate.
"""

from __future__ import annotations

from contextlib import contextmanager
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
EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1007b_dense1024_minimax_cqr_7417ba4a.json"
ORIGINAL = sub._e084_cholesky_orthonormalize512
ORIGINAL_EIGH = torch.linalg.eigh
BASE_BETAS = (
    1.47174897,
    1.46393031,
    1.45617974,
    1.39374043,
    1.13643582,
    0.64699501,
    0.36877402,
)
ROTATIONS = (17, 5907, 99173, 20260703)


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "dense"
    )


@torch.no_grad()
def minimax_cqr(
    matrix: torch.Tensor,
    *,
    factors: int,
    schedule_precision: str,
    **_,
) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(schedule_precision)
    try:
        gram = matrix.mT @ matrix
        batch, rank, _ = gram.shape
        identity = torch.eye(
            rank, device=matrix.device, dtype=matrix.dtype
        ).expand(batch, -1, -1)
        alpha = 4.1 * gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        operator = gram / alpha[:, :, None]
        inverse_root = identity * (1.39507071**0.5)
        betas = BASE_BETAS + ((0.375,) if factors == 8 else ())
        for coefficient in betas:
            inner = operator @ inverse_root
            error = torch.baddbmm(
                identity,
                inverse_root,
                inner,
                beta=1.0,
                alpha=-1.0,
            )
            factor = torch.baddbmm(
                error,
                error,
                error,
                beta=0.5,
                alpha=coefficient,
            )
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            inverse_root = inverse_root @ factor
        inverse_root /= alpha.sqrt()[:, :, None]
        return matrix @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def minimax_direct_qr(
    matrix: torch.Tensor,
    *,
    factors: int,
    schedule_precision: str,
    **_,
) -> torch.Tensor:
    """Apply the factors to Q itself, rebuilding E=I-Q.T@Q each round."""
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(schedule_precision)
    try:
        initial_gram = matrix.mT @ matrix
        batch, rank, _ = initial_gram.shape
        identity = torch.eye(
            rank, device=matrix.device, dtype=matrix.dtype
        ).expand(batch, -1, -1)
        alpha = 4.1 * initial_gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        result = matrix * (1.39507071 / alpha).sqrt()[:, None, :]
        betas = BASE_BETAS + ((0.375,) if factors == 8 else ())
        for coefficient in betas:
            gram = result.mT @ result
            error = -gram
            error.diagonal(dim1=-2, dim2=-1).add_(1.0)
            factor = torch.baddbmm(
                error,
                error,
                error,
                beta=0.5,
                alpha=coefficient,
            )
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            result = result @ factor
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(name: str):
    if name == "production":
        function = ORIGINAL
    else:
        factors = 7 if "seven" in name else 8
        precision = "highest" if name.endswith("highest") else "high"
        implementation = (
            minimax_direct_qr if name.startswith("q") else minimax_cqr
        )

        def function(matrix, **kwargs):
            return implementation(
                matrix,
                factors=factors,
                schedule_precision=precision,
                **kwargs,
            )

    sub._e084_cholesky_orthonormalize512 = function
    try:
        yield
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, name: str, audit: bool = False):
    exact = {"calls": 0, "rows": 0}

    def eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (1024, 1024):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    if audit:
        torch.linalg.eigh = eigh
    try:
        with patched(name):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def elapsed(function) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def measure(function, repeats: int = 16) -> dict:
    for _ in range(3):
        output = function()
        del output
    samples = [elapsed(function) for _ in range(repeats)]
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
    }


def paired_parent(data, candidate: str, pairs: int = 20) -> dict:
    for name in ("production", candidate, candidate, "production"):
        output, _ = parent(data, name)
        del output
    rows = []
    for index in range(pairs):
        order = ("production", candidate)
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name in order:
            row[name] = elapsed(lambda name=name: parent(data, name)[0])
        rows.append(row)
    savings = [row["production"] - row[candidate] for row in rows]
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(
            row["production"] for row in rows
        ),
        "candidate_median_ms": statistics.median(
            row[candidate] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = matrix_for()

    captured = None
    captured_kwargs = None

    def capture(matrix, **kwargs):
        nonlocal captured, captured_kwargs
        if captured is None:
            captured = matrix.detach().clone()
            captured_kwargs = dict(kwargs)
        return ORIGINAL(matrix, **kwargs)

    sub._e084_cholesky_orthonormalize512 = capture
    try:
        baseline = sub.custom_kernel(data)
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL
    baseline_checker = list(check_implementation(data, baseline))
    del baseline
    if captured is None:
        raise RuntimeError("dense1024 CQR512 callsite was not captured")

    variants = (
        "production",
        "seven_high",
        "eight_high",
        "eight_highest",
        "qseven_high",
        "qeight_high",
    )
    stage = {}
    for name in variants:
        if name == "production":
            function = lambda: ORIGINAL(captured, **captured_kwargs)
        else:
            factors = 7 if "seven" in name else 8
            precision = "highest" if name.endswith("highest") else "high"
            implementation = (
                minimax_direct_qr if name.startswith("q") else minimax_cqr
            )
            function = lambda factors=factors, precision=precision, implementation=implementation: implementation(
                captured,
                factors=factors,
                schedule_precision=precision,
                **captured_kwargs,
            )
        output = function()
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        gram = output.mT @ output
        gram.diagonal(dim1=-2, dim2=-1).sub_(1.0)
        torch.set_float32_matmul_precision(previous)
        stage[name] = {
            "timing": measure(function),
            "finite": bool(torch.isfinite(output).all().item()),
            "orth_l1_max": float(gram.abs().sum(dim=1).amax()),
            "orth_fro_scaled_max": float(
                (gram.norm(dim=(-2, -1)) / 512**0.5).max()
            ),
        }
        del output, gram

    screens = {}
    production_exact = None
    for name in variants[1:]:
        output, exact = parent(data, name, audit=True)
        checker = list(check_implementation(data, output))
        del output
        if production_exact is None:
            base_output, production_exact = parent(
                data, "production", audit=True
            )
            del base_output
        screens[name] = {
            "checker": checker,
            "exact": exact,
            "safe": bool(
                checker[0]
                and exact["rows"] <= production_exact["rows"]
                and stage[name]["finite"]
                and stage[name]["timing"]["median_ms"]
                < stage["production"]["timing"]["median_ms"] - 0.25
            ),
        }

    candidates = [name for name, row in screens.items() if row["safe"]]
    selected = min(
        candidates,
        key=lambda name: stage[name]["timing"]["median_ms"],
        default=None,
    )
    parent_timing = None
    rotations = []
    decision = "NO_GO"
    if selected is not None:
        parent_timing = paired_parent(data, selected)
        safe = bool(
            parent_timing["paired_saving_median_ms"] >= 0.35
            and parent_timing["wins"] >= 15
        )
        if safe:
            for rotation in ROTATIONS:
                local = matrix_for(rotation)
                output, exact = parent(local, selected, audit=True)
                checker = list(check_implementation(local, output))
                row = {
                    "rotation": rotation,
                    "checker": checker,
                    "exact": exact,
                    "passed": bool(checker[0] and exact["rows"] == 0),
                }
                rotations.append(row)
                del local, output
                if not row["passed"]:
                    safe = False
                    break
        if safe and len(rotations) == len(ROTATIONS):
            decision = "PROMOTE"

    result = {
        "experiment": "E1007b dense1024 minimax CQR512",
        "source_sha256": EXPECTED,
        "baseline_checker": baseline_checker,
        "production_exact": production_exact,
        "stage": stage,
        "screens": screens,
        "selected": selected,
        "parent": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "source_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
