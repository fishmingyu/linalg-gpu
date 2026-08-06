"""E1001b follow-up: attribute exact fallback and low-scale orthogonality."""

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
OUTPUT = ROOT / "results/e1001b_dense2048_failure_diagnosis_8587238f.json"


@torch.no_grad()
def normalized_quintic(matrix: torch.Tensor) -> torch.Tensor:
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
        root_alpha = alpha.sqrt()[:, :, None]
        scaled = gram / alpha[:, :, None]
        inverse_root = identity.clone()
        for _ in range(6):
            error = identity - inverse_root @ (scaled @ inverse_root)
            factor = identity + 0.5 * error + 0.375 * (error @ error)
            inverse_root = inverse_root @ factor
            inverse_root = 0.5 * (inverse_root + inverse_root.mT)
        # Keep both GEMM operands in a moderate exponent range.  The current
        # implementation instead enlarges inverse_root by 1/sqrt(alpha).
        return (matrix / root_alpha) @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def mode_patch(mode: str):
    original_split = sub.spectral_split_eigh_2048
    original_invsqrt = sub._e1001_late_high_invsqrt_cqr
    if mode == "baseline_cqr":
        def split(*args, **kwargs):
            kwargs["root_late_high_invsqrt"] = False
            return original_split(*args, **kwargs)
        sub.spectral_split_eigh_2048 = split
    elif mode == "normalized_quintic":
        sub._e1001_late_high_invsqrt_cqr = normalized_quintic
    elif mode != "current_quintic":
        raise ValueError(mode)
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = original_split
        sub._e1001_late_high_invsqrt_cqr = original_invsqrt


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
        with mode_patch(mode):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh
    finite = bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )
    checker = parse_checker(check_implementation(data, output))
    del output
    return {"mode": mode, "exact_n2048": exact, "finite": finite, "checker": checker}


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    modes = ("current_quintic", "baseline_cqr", "normalized_quintic")
    result = {"source_sha256": digest, "rotation2": [], "scale_sweep": []}

    declared = _combine(224466, 2)
    rotation2 = generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )
    for mode in modes:
        row = run(rotation2, mode)
        result["rotation2"].append(row)
        print("rotation2", row, flush=True)
    del rotation2

    base = generate_input(
        8, 2048, 1, benchmark_input_seed(101), "dense"
    )
    for exponent in (-16, -20, -22, -23, -24, -25, -28):
        data = (base * math.ldexp(1.0, exponent)).contiguous()
        case = {"exponent": exponent, "modes": []}
        for mode in modes:
            row = run(data, mode)
            case["modes"].append(row)
            print("scale", exponent, row, flush=True)
        result["scale_sweep"].append(case)
        del data

    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
