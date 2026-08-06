"""E932: replace nearrank's materialized P^128 projector by Chebyshev apply.

The production route forms a full n1024 projector, squares it six times, then
applies the result once more to 256 vectors.  The nearrank spectrum has a
deterministic gap: the wanted eigenvalues are in [1e-8, 1e-6], while the
positive spectrum starts at 1e-1.  A Chebyshev filter can therefore act only
on the 256 coordinate seeds, avoiding every square projector GEMM.

This is research-only.  It patches the route in-process and records both the
checker and complete-parent timing; production submission.py is untouched.
"""

from __future__ import annotations

from contextlib import contextmanager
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


EXPECTED_HASH = "801985b830d3e693b26d9b1bfe4d12c0a806353e3dec0d87b909b26aa3839f44"
ORIGINAL = sub.nearrank1024_qr_candidate
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)
DEGREES = (14, 16, 18, 20, 22, 24)


def chebyshev_null_filter(
    matrix: torch.Tensor, upper: torch.Tensor, degree: int
) -> torch.Tensor:
    """Apply normalized T_degree(B) to E[:, :256].

    B maps the unwanted normalized spectral interval [0.1, 1] to [-1, 1].
    Dividing each recurrence state by T_k(B(0)) keeps the wanted component
    near unit scale while the unwanted component decays exponentially.
    """

    batch, n, _ = matrix.shape
    rank = n // 4
    seed = torch.eye(n, device=matrix.device, dtype=matrix.dtype)[
        :, :rank
    ].expand(batch, -1, -1).clone()
    lower_bound = 0.1
    upper_bound = 1.0
    interval = upper_bound - lower_bound
    center = upper_bound + lower_bound
    x_zero = -center / interval

    # T_0(B)E / T_0(B(0)).  T_1 needs no GEMM because A@E is a column slice.
    previous = seed
    t_previous = 1.0
    t_current = x_zero
    current = (
        (2.0 / interval)
        * matrix[:, :, :rank]
        / upper[:, None, None]
        - (center / interval) * seed
    ) / t_current
    for _ in range(2, degree + 1):
        t_next = 2.0 * x_zero * t_current - t_previous
        product = matrix @ current
        next_state = (
            (4.0 * t_current / (interval * t_next))
            * product
            / upper[:, None, None]
            - (2.0 * center * t_current / (interval * t_next)) * current
            - (t_previous / t_next) * previous
        )
        previous, current = current, next_state
        t_previous, t_current = t_current, t_next
    return current


@torch.no_grad()
def candidate_nearrank(
    matrix: torch.Tensor,
    *,
    qr_module=None,
    split_fn=None,
    cholesky_fn=None,
    compact_wy_fn=None,
    low_precision_projector: bool = False,
    low_precision_sign: bool = False,
    degree: int,
):
    if cholesky_fn is None:
        cholesky_fn = sub.cholesky_orthonormalize
    if compact_wy_fn is None:
        compact_wy_fn = sub.compact_wy_orthogonalize_1024x384
    previous_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch, n, _ = matrix.shape
        nullity, positive_rank = n // 4, 3 * n // 4
        eye = torch.eye(n, device=matrix.device).expand(batch, -1, -1)

        ratio = 10.0 ** (1.0 / (positive_rank - 1))
        trace_constant = 0.1 * (ratio**positive_rank - 1.0) / (ratio - 1.0)
        upper = matrix.diagonal(dim1=-2, dim2=-1).sum(dim=-1) / trace_constant
        null = chebyshev_null_filter(matrix, upper, degree)
        # Unlike production's P^64 -> CQR -> P^64 sequence, the polynomial
        # ends immediately before this authoritative orthogonalization.
        null = cholesky_fn(null, passes=1, ridge=1.0e-6)

        qr_seed = torch.empty((batch, n, 384), device=matrix.device)
        qr_seed[:, :, :nullity] = null
        qr_seed[:, :, nullity:] = eye[:, :, nullity:384]
        full_basis = compact_wy_fn(
            qr_module,
            qr_seed,
            complete=True,
            newton_steps=0,
            paired_replay=True,
        )
        null = full_basis[:, :, :nullity]
        positive = full_basis[:, :, nullity:]
        projected = positive.mT @ matrix @ positive
        rotation, positive_values = sub.nearrank_positive768_candidate(
            projected,
            split_fn=split_fn,
            low_precision_sign=low_precision_sign,
        )
        vectors = torch.cat((null, positive @ rotation), dim=-1)
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat(
            (
                torch.zeros((batch, nullity), device=matrix.device),
                positive_values,
            ),
            dim=-1,
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous_precision)


@contextmanager
def patched(degree: int | None):
    if degree is None:
        replacement = ORIGINAL
    else:
        def replacement(*args, **kwargs):
            return candidate_nearrank(*args, degree=degree, **kwargs)
    sub.nearrank1024_qr_candidate = replacement
    try:
        yield
    finally:
        sub.nearrank1024_qr_candidate = ORIGINAL


def parent(data: torch.Tensor, degree: int | None):
    with patched(degree):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )

    screen = []
    passing = []
    for degree in DEGREES:
        output = parent(data, degree)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        parent(data, degree)
        torch.cuda.synchronize()
        samples = [elapsed(lambda d=degree: parent(data, d)) for _ in range(5)]
        screen.append(
            {
                "degree": degree,
                "checker": check,
                "median_ms": statistics.median(samples),
                "samples_ms": samples,
            }
        )
        if check[0]:
            passing.append(degree)

    checks = []
    timing = None
    if passing:
        selected = min(passing)
        for rotation in (None, *ROTATIONS):
            declared = 770005 if rotation is None else _combine(770005, rotation)
            rotated = generate_input(
                60,
                1024,
                0,
                benchmark_input_seed(declared),
                "nearrank",
            )
            output = parent(rotated, selected)
            torch.cuda.synchronize()
            checks.append(
                {
                    "rotation": rotation,
                    "checker": list(check_implementation(rotated, output)),
                }
            )

        parent(data, None)
        parent(data, selected)
        torch.cuda.synchronize()
        samples = {"baseline": [], "candidate": []}
        savings = []
        for pair in range(20):
            order = (None, selected) if pair % 2 == 0 else (selected, None)
            local = {}
            for degree in order:
                label = "baseline" if degree is None else "candidate"
                local[label] = elapsed(lambda d=degree: parent(data, d))
                samples[label].append(local[label])
            savings.append(local["baseline"] - local["candidate"])
        timing = {
            "selected_degree": selected,
            "median_ms": {
                key: statistics.median(value) for key, value in samples.items()
            },
            "samples_ms": samples,
            "paired_savings_ms": savings,
            "median_paired_saving_ms": statistics.median(savings),
            "candidate_wins": sum(value > 0.0 for value in savings),
        }

    result = {
        "experiment": "E932 nearrank rectangular Chebyshev null filter",
        "submission_sha256": digest,
        "screen": screen,
        "rotation_checks": checks,
        "timing": timing,
    }
    path = ROOT / f"results/e932_nearrank_chebyshev_filter_{digest[:8]}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
