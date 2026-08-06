"""E1006e: absorb minimax Gram scaling into the initial diagonal."""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from reference import check_implementation
from research.e1006d_dense2048_symmetry_cadence import matrix_for
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1006e_dense2048_absorbed_scale_7417ba4a.json"
ORIGINAL = sub._dense2048_minimax4_orthonormalize
BETAS = (1.44951506, 1.35477029, 1.01066908, 0.34224671)


@torch.no_grad()
def absorbed(matrix: torch.Tensor) -> torch.Tensor:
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
        diagonal = (1.33634625 / alpha[:, 0]).sqrt()
        inverse_root = torch.diag_embed(diagonal[:, None].expand(-1, rank))
        for coefficient in BETAS:
            inner = gram @ inverse_root
            error = torch.baddbmm(
                identity, inverse_root, inner, beta=1.0, alpha=-1.0
            )
            factor = torch.baddbmm(
                error, error, error, beta=0.5, alpha=coefficient
            )
            factor.diagonal(dim1=-2, dim2=-1).add_(1.0)
            inverse_root = inverse_root @ factor
        return matrix @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(candidate: bool):
    sub._dense2048_minimax4_orthonormalize = absorbed if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._dense2048_minimax4_orthonormalize = ORIGINAL


def call(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    result = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return result


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix_for()
    checks = {}
    for name, flag in (("production", False), ("absorbed", True)):
        output = call(data, flag)
        checks[name] = list(check_implementation(data, output))
        del output
    for flag in (False, True, False, True):
        output = call(data, flag)
        del output
    rows = []
    for repeat in range(24):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        row = {}
        for flag in order:
            row["absorbed" if flag else "production"] = elapsed_ms(
                lambda flag=flag: call(data, flag)
            )
        rows.append(row)
    savings = [row["production"] - row["absorbed"] for row in rows]
    result = {
        "experiment": "E1006e absorbed minimax scale",
        "source_sha256": digest,
        "checks": checks,
        "timing": {
            "pairs": len(rows),
            "production_median_ms": statistics.median(
                row["production"] for row in rows
            ),
            "absorbed_median_ms": statistics.median(
                row["absorbed"] for row in rows
            ),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0.0 for value in savings),
            "rows": rows,
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"checks": checks, "timing": result["timing"]}, indent=2))


if __name__ == "__main__":
    main()
