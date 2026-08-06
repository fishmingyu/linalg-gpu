"""E1001b: screen minimal numerical repairs for the E997e regression."""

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
import submission as sub


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8587238fe657d667b9e51467516fd6c2a38706a6cae3080309b3d44b566e0b58"
OUTPUT = ROOT / "results/e1001b_dense2048_repair_screen_8587238f.json"


@torch.no_grad()
def repaired(matrix: torch.Tensor, mode: str) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = matrix.mT @ matrix
        rank = gram.shape[-1]
        identity = torch.eye(
            rank, device=matrix.device, dtype=matrix.dtype
        ).expand(matrix.shape[0], -1, -1)
        alpha = 2.05 * gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        scaled = gram / alpha[:, :, None]
        inverse_root = identity.clone()
        for step in range(6):
            if mode == "last_iteration_highest" and step == 5:
                torch.set_float32_matmul_precision("highest")
            error = identity - inverse_root @ (scaled @ inverse_root)
            factor = identity + 0.5 * error + 0.375 * (error @ error)
            inverse_root = inverse_root @ factor
            inverse_root = 0.5 * (inverse_root + inverse_root.mT)
        inverse_root /= alpha.sqrt()[:, :, None]
        if mode == "final_gemm_highest":
            torch.set_float32_matmul_precision("highest")
        result = matrix @ inverse_root
        if mode in ("output_newton_high", "output_newton_highest"):
            torch.set_float32_matmul_precision(
                "highest" if mode.endswith("highest") else "high"
            )
            correction = result.mT @ result
            correction.mul_(-0.5)
            correction.diagonal(dim1=-2, dim2=-1).add_(1.5)
            result = result @ correction
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(mode: str):
    original = sub._e1001_late_high_invsqrt_cqr
    if mode != "current":
        sub._e1001_late_high_invsqrt_cqr = lambda matrix: repaired(matrix, mode)
    try:
        yield
    finally:
        sub._e1001_late_high_invsqrt_cqr = original


@torch.no_grad()
def run(data: torch.Tensor, mode: str) -> dict:
    original_eigh = torch.linalg.eigh
    exact = {"calls": 0, "rows": 0}

    def counted(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return original_eigh(value, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        with patched(mode):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh
    checker = parse_checker(check_implementation(data, output))
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    del output
    return {"mode": mode, "exact_n2048": exact, "finite": finite, "checker": checker}


def matrix_for(rotation: int | None = None):
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    modes = (
        "current",
        "final_gemm_highest",
        "last_iteration_highest",
        "output_newton_high",
        "output_newton_highest",
    )
    cases = [
        ("actual", matrix_for()),
        ("rotation_2", matrix_for(2)),
        ("rotation_20260703", matrix_for(20260703)),
    ]
    base = generate_input(8, 2048, 1, benchmark_input_seed(101), "dense")
    cases.extend(
        (
            f"scale_2^{exponent}",
            (base * math.ldexp(1.0, exponent)).contiguous(),
        )
        for exponent in (-23, -24)
    )
    result = {"source_sha256": digest, "cases": []}
    for label, data in cases:
        case = {"label": label, "modes": []}
        for mode in modes:
            row = run(data, mode)
            case["modes"].append(row)
            print(label, row, flush=True)
        result["cases"].append(case)
        del data
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
