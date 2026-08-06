"""E1006d: delete redundant minimax4 transpose averages.

The exact iteration is a polynomial in a symmetric Gram, hence every inverse
root is symmetric.  TF32 products break exact commutation, so this experiment
measures how often the transpose average is numerically required.  Research
only; the production source is patched in memory and never edited.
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
EXPECTED = "5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f"
OUTPUT = ROOT / "results/e1006d_dense2048_symmetry_cadence_5d7b5c06.json"
ORIGINAL = sub._dense2048_minimax4_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh
BETAS = (1.44951506, 1.35477029, 1.01066908, 0.34224671)


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 224466 if rotation is None else _combine(224466, rotation)
    return generate_input(8, 2048, 1, benchmark_input_seed(declared), "dense")


def candidate(matrix: torch.Tensor, cadence: str) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = matrix.mT @ matrix
        batch, rank, _ = gram.shape
        identity = torch.eye(
            rank, device=matrix.device, dtype=matrix.dtype
        ).expand(batch, -1, -1)
        alpha = 2.05 * gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        operator = gram / alpha[:, :, None]
        inverse_root = identity * 1.1560044333825021
        for index, coefficient in enumerate(BETAS):
            inner = operator @ inverse_root
            error = torch.baddbmm(
                identity, inverse_root, inner, beta=1.0, alpha=-1.0
            )
            factor = torch.baddbmm(
                error, error, error, beta=0.5, alpha=coefficient
            )
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            product = inverse_root @ factor
            symmetrize = (
                cadence == "every"
                or (cadence == "last_two" and index >= 2)
                or (cadence == "final" and index == len(BETAS) - 1)
            )
            inverse_root = (
                torch.lerp(product, product.mT, 0.5)
                if symmetrize else product
            )
        inverse_root /= alpha.sqrt()[:, :, None]
        return matrix @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(cadence: str):
    if cadence == "production":
        yield
        return
    sub._dense2048_minimax4_orthonormalize = (
        lambda matrix: candidate(matrix, cadence)
    )
    try:
        yield
    finally:
        sub._dense2048_minimax4_orthonormalize = ORIGINAL


@torch.no_grad()
def call(data: torch.Tensor, cadence: str):
    exact = {"calls": 0, "rows": 0}

    def counted(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        with patched(cadence):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, exact


def elapsed_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix_for()
    variants = ("production", "last_two", "final", "none")
    checks = {}
    for name in variants:
        output, exact = call(data, name)
        checks[name] = {
            "checker": list(check_implementation(data, output)),
            "exact": exact,
            "finite": bool(
                torch.isfinite(output[0]).all()
                and torch.isfinite(output[1]).all()
            ),
        }
        del output
    for name in variants:
        for _ in range(2):
            output, _ = call(data, name)
            del output
    samples = {name: [] for name in variants}
    paired = {name: [] for name in variants if name != "production"}
    for repeat in range(16):
        order = variants if repeat % 2 == 0 else tuple(reversed(variants))
        row = {}
        for name in order:
            row[name] = elapsed_ms(lambda name=name: call(data, name))
            samples[name].append(row[name])
        for name in paired:
            paired[name].append(row["production"] - row[name])
    result = {
        "experiment": "E1006d dense2048 symmetry cadence",
        "source_sha256": digest,
        "default_queue_only": True,
        "checks": checks,
        "timing": {
            name: {
                "median_ms": statistics.median(samples[name]),
                "paired_saving_median_ms": (
                    0.0 if name == "production"
                    else statistics.median(paired[name])
                ),
                "wins": (
                    None if name == "production"
                    else sum(value > 0.0 for value in paired[name])
                ),
                "samples_ms": samples[name],
            }
            for name in variants
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"checks": checks, "timing": result["timing"]}, indent=2))


if __name__ == "__main__":
    main()
