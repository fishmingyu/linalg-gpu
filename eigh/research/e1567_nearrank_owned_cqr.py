"""E1567: replace the two remaining system CQRs on nearrank1024.

The two candidates are deliberately shape-local mathematical assets rather than
benchmark dispatch: rank-256 uses the existing owned POTRF/TRSM, while rank-384
is factored as a 2x2 block Cholesky with the existing rank-192 kernels.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "submission.py"
OUTPUT = ROOT / "results/e1567_nearrank_owned_cqr.json"
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
DECLARED = 770005
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159, 999)
ORIGINAL = sub._nearrank_certified_cholesky
ORIGINAL_RECURSIVE = sub._nearrank_recursive_orthogonalize


def digest() -> str:
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


@torch.no_grad()
def owned256(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    return sub._e084_cholesky_orthonormalize256(
        matrix,
        passes=int(kwargs.get("passes", 2)),
        ridge=float(kwargs.get("ridge", 1.0e-5)),
        final_ridge=float(kwargs.get("final_ridge", 1.0e-8)),
        inverse_precision=str(kwargs.get("inverse_precision", "highest")),
        gram_precision=str(kwargs.get("gram_precision", "highest")),
    )


@torch.no_grad()
def owned384(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    gram_precision = str(kwargs.get("gram_precision", "highest"))
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        local_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        gram.diagonal(dim1=-2, dim2=-1).add_(local_ridge * scale[:, None])

        batch, rows, _ = result.shape
        l00 = torch.empty((batch, 192, 192), device=result.device)
        sub._rankdef_potrf192_kernel().launch(
            (batch, 1, 1),
            (256, 1, 1),
            (gram[:, :192, :192], l00, batch, 0.0),
            shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
        )
        l10 = sub._rankdef_right_solve192(gram[:, 192:, :192].contiguous(), l00)
        schur = torch.baddbmm(
            gram[:, 192:, 192:], l10, l10.mT, beta=1.0, alpha=-1.0
        )
        l11 = torch.empty_like(l00)
        sub._rankdef_potrf192_kernel().launch(
            (batch, 1, 1),
            (256, 1, 1),
            (schur, l11, batch, 0.0),
            shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
        )

        output = torch.empty_like(result)
        y0 = sub._rankdef_right_solve192(result[:, :, :192].contiguous(), l00)
        output[:, :, :192] = y0
        residual = torch.baddbmm(
            result[:, :, 192:], y0, l10.mT, beta=1.0, alpha=-1.0
        )
        output[:, :, 192:] = sub._rankdef_right_solve192(residual, l11)
        result = output
    return result


@contextlib.contextmanager
def patched(mode: str):
    calls: list[dict] = []

    @torch.no_grad()
    def selected(matrix: torch.Tensor, **kwargs):
        rank = matrix.shape[-1]
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        if rank == 256 and mode in ("owned256", "both"):
            output = owned256(matrix, **kwargs)
            route = "owned256"
        elif rank == 384 and mode in ("owned384", "both"):
            output = owned384(matrix, **kwargs)
            route = "owned384"
        else:
            output = ORIGINAL(matrix, **kwargs)
            route = "system"
        end.record()
        calls.append({
            "shape": list(matrix.shape),
            "route": route,
            "begin": begin,
            "end": end,
        })
        return output

    @torch.no_grad()
    def selected_recursive(matrix: torch.Tensor, **kwargs):
        if matrix.shape[-1] != 384:
            return ORIGINAL_RECURSIVE(matrix, **kwargs)
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        if mode in ("owned384", "both"):
            output = owned384(matrix, **kwargs)
            route = "owned384"
        else:
            output = ORIGINAL_RECURSIVE(matrix, **kwargs)
            route = "system"
        end.record()
        calls.append({
            "shape": list(matrix.shape),
            "route": route,
            "begin": begin,
            "end": end,
        })
        return output

    sub._nearrank_certified_cholesky = selected
    sub._nearrank_recursive_orthogonalize = selected_recursive
    try:
        yield calls
    finally:
        sub._nearrank_certified_cholesky = ORIGINAL
        sub._nearrank_recursive_orthogonalize = ORIGINAL_RECURSIVE


@torch.no_grad()
def call(data: torch.Tensor, mode: str):
    with patched(mode) as calls:
        output = sub.custom_kernel(data)
    return output, calls


def elapsed(data: torch.Tensor, mode: str):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output, calls = call(data, mode)
    end.record()
    end.synchronize()
    phases = [
        {
            "shape": row["shape"],
            "route": row["route"],
            "milliseconds": float(row["begin"].elapsed_time(row["end"])),
        }
        for row in calls
    ]
    del output
    return float(begin.elapsed_time(end)), phases


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(60, 1024, 0, benchmark_input_seed(DECLARED), "nearrank")
    result = {
        "experiment": "E1567 nearrank owned rank256/rank384 CQR",
        "source_sha256": EXPECTED,
        "modes": {},
        "rotations": [],
    }
    modes = ("system", "owned256", "owned384", "both")
    for mode in modes:
        output, calls = call(data, mode)
        torch.cuda.synchronize()
        checked = list(check_implementation(data, output))
        phases = [
            {
                "shape": list(row["shape"]),
                "route": row["route"],
                "milliseconds": float(row["begin"].elapsed_time(row["end"])),
            }
            for row in calls
        ]
        del output
        for _ in range(2):
            warm, _ = call(data, mode)
            del warm
        torch.cuda.synchronize()
        samples = []
        phase_samples = []
        for _ in range(9):
            clear_l2_cache()
            value, local_phases = elapsed(data, mode)
            samples.append(value)
            phase_samples.append(local_phases)
        result["modes"][mode] = {
            "checker": checked,
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
            "first_phases": phases,
            "phase_samples": phase_samples,
        }

    baseline = result["modes"]["system"]["median_ms"]
    passing = []
    for mode in modes[1:]:
        row = result["modes"][mode]
        row["saving_ms"] = baseline - row["median_ms"]
        if row["checker"][0] and row["saving_ms"] >= 0.10:
            passing.append(mode)
    if passing:
        best = max(passing, key=lambda mode: result["modes"][mode]["saving_ms"])
        result["best"] = best
        for rotation in ROTATIONS:
            seed = _combine(DECLARED, rotation)
            rotated = generate_input(60, 1024, 0, seed, "nearrank")
            output, _ = call(rotated, best)
            result["rotations"].append({
                "rotation": rotation,
                "seed": seed,
                "checker": list(check_implementation(rotated, output)),
                "finite": bool(
                    torch.isfinite(output[0]).all().item()
                    and torch.isfinite(output[1]).all().item()
                ),
            })
            del rotated, output
    result["promote"] = bool(
        result.get("best")
        and len(result["rotations"]) == len(ROTATIONS)
        and all(row["checker"][0] and row["finite"] for row in result["rotations"])
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
