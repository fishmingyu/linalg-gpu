"""E1001c: six-step TF32 quintic inverse-sqrt on late nearrank CQR192.

This is a stage gate.  It captures production checkpoint operands, compares
the fixed E997e six-step method with the owned CQR192, and writes enough data
to decide whether a full parent substitution can possibly save 0.3 ms.
Default CUDA queue only; no stream/event timing.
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
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e1001c_nearrank_quintic_stage_e33fa851.json"
TARGETS = (2, 3, 4, 5)
ORIGINAL = sub._rankdef_cqr192


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for() -> torch.Tensor:
    return generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )


@torch.no_grad()
def matrix_invsqrt_cqr6(value: torch.Tensor) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = value.mT @ value
        rank = gram.shape[-1]
        identity = torch.eye(
            rank, device=value.device, dtype=value.dtype
        ).expand(value.shape[0], -1, -1)
        alpha = 2.05 * gram.diagonal(dim1=-2, dim2=-1).mean(
            dim=-1, keepdim=True
        )
        scaled = gram / alpha[:, :, None]
        inverse_root = identity.clone()
        for _ in range(6):
            error = identity - inverse_root @ (scaled @ inverse_root)
            factor = identity + 0.5 * error + 0.375 * (error @ error)
            inverse_root = inverse_root @ factor
            inverse_root = (inverse_root + inverse_root.mT) * 0.5
        inverse_root /= alpha.sqrt()[:, :, None]
        return value @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def capture_operands(captured: dict[int, torch.Tensor]):
    calls = 0

    def wrapped(matrix, *args, **kwargs):
        nonlocal calls
        index = calls
        calls += 1
        if index in TARGETS:
            captured[index] = matrix.detach().clone()
        return ORIGINAL(matrix, *args, **kwargs)

    sub._rankdef_cqr192 = wrapped
    try:
        yield
    finally:
        sub._rankdef_cqr192 = ORIGINAL


def synchronized_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


def paired_stage(value: torch.Tensor, pairs: int = 12) -> dict:
    functions = {
        "production": lambda: ORIGINAL(
            value, ridge=1.0e-6, gram_precision="highest"
        ),
        "candidate": lambda: matrix_invsqrt_cqr6(value),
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
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def quality(value: torch.Tensor) -> dict:
    candidate = matrix_invsqrt_cqr6(value)
    production = ORIGINAL(
        value, ridge=1.0e-6, gram_precision="highest"
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        identity = torch.eye(
            value.shape[-1], device=value.device
        ).expand(value.shape[0], -1, -1)
        result = {}
        for label, output in (
            ("production", production), ("candidate", candidate)
        ):
            error = output.mT @ output - identity
            result[label] = {
                "finite": bool(torch.isfinite(output).all().item()),
                "orth_scaled_fro_max": float(
                    (error.norm(dim=(-2, -1)) / value.shape[-1] ** 0.5).max()
                ),
                "orth_max_abs": float(error.abs().max()),
            }
        cross = production.mT @ candidate
        singular = torch.linalg.svdvals(cross[: min(8, cross.shape[0])])
        result["sample_subspace_min_singular"] = float(singular.min())
        return result
    finally:
        torch.set_float32_matmul_precision(previous)


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    data = matrix_for()
    captured: dict[int, torch.Tensor] = {}
    with capture_operands(captured):
        baseline = sub.custom_kernel(data)
    result = {
        "experiment": "E1001c nearrank late CQR192 quintic stage",
        "source_sha256": observed,
        "default_queue_only": True,
        "baseline_checker": list(check_implementation(data, baseline)),
        "targets": {},
        "decision": "NO_GO_STAGE",
    }
    if set(captured) != set(TARGETS):
        raise RuntimeError(f"captured {sorted(captured)}, expected {TARGETS}")
    del baseline, data
    for index in TARGETS:
        value = captured.pop(index)
        print("target", index, list(value.shape), flush=True)
        row = {
            "shape": list(value.shape),
            "quality": quality(value),
            "timing": paired_stage(value),
        }
        result["targets"][str(index)] = row
        print(index, row, flush=True)
        del value
        torch.cuda.empty_cache()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("output", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
