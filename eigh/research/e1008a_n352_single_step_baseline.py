"""E1008a source-locked baseline for one n352 half matrix-sign step.

Measures the production symmetric X^2 kernel, X*X^2 plus affine/symmetric
epilogue kernel, and their two-launch composition.  Timing uses only the
default CUDA queue and synchronized host wall time (no Stream/Event APIs).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "7417ba4a646439723729f2001dc7f6f2de3a4d375ef2472982843685fe20841d"
OUTPUT = ROOT / "results/e1008a_n352_single_step_baseline_7417ba4a.json"
N = 352
GRID_TILES = 21


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


@torch.no_grad()
def sign_input(batch: int, declared_seed: int) -> torch.Tensor:
    matrix = generate_input(
        batch, N, 1, benchmark_input_seed(declared_seed), "dense"
    )
    _, lower, upper = sub._e096_fused_lanczos3(matrix)
    center = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    eye = torch.eye(N, device=matrix.device).expand(batch, -1, -1)
    return (
        (matrix - center[:, None, None] * eye) / radius[:, None, None]
    ).half()


def square_launch(state: torch.Tensor, square: torch.Tensor) -> None:
    sub._e202_n352_symmetric_square_kernel[(state.shape[0], GRID_TILES, 1)](
        state,
        square,
        n=N,
        block=64,
        num_warps=4,
        num_stages=1,
    )


def update_launch(
    state: torch.Tensor, square: torch.Tensor, output: torch.Tensor
) -> None:
    sub._e202_n352_symmetric_sign_update_kernel[
        (state.shape[0], GRID_TILES, 1)
    ](
        state,
        square,
        output,
        n=N,
        block=64,
        alpha=1.5,
        num_warps=4,
        num_stages=1,
    )


def step_launch(
    state: torch.Tensor, square: torch.Tensor, output: torch.Tensor
) -> None:
    square_launch(state, square)
    update_launch(state, square, output)


def elapsed_ms(function, *, repetitions: int, cold: bool) -> float:
    if cold:
        clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    for _ in range(repetitions):
        function()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - begin) / 1.0e6 / repetitions


def timing(function, *, burst: int = 100, samples: int = 20) -> dict:
    for _ in range(5):
        function()
    torch.cuda.synchronize()
    latency = [
        elapsed_ms(function, repetitions=1, cold=False) for _ in range(samples)
    ]
    warm_burst = [
        elapsed_ms(function, repetitions=burst, cold=False)
        for _ in range(samples)
    ]
    cold_burst = [
        elapsed_ms(function, repetitions=burst, cold=True)
        for _ in range(samples)
    ]
    return {
        "latency_median_ms": statistics.median(latency),
        "warm_burst_per_step_median_ms": statistics.median(warm_burst),
        "cold_burst_per_step_median_ms": statistics.median(cold_burst),
        "latency_samples_ms": latency,
        "warm_burst_per_step_samples_ms": warm_burst,
        "cold_burst_per_step_samples_ms": cold_burst,
        "burst": burst,
    }


def instruction_counts(compiled) -> dict:
    asm = getattr(compiled, "asm", {})
    ptx = asm.get("ptx", "") if isinstance(asm, dict) else ""
    ttgir = asm.get("ttgir", "") if isinstance(asm, dict) else ""
    metadata = getattr(compiled, "metadata", None)
    return {
        "ptx_bytes": len(ptx),
        "tcgen05_mma": ptx.count("tcgen05.mma"),
        "tcgen05_alloc": ptx.count("tcgen05.alloc"),
        "tcgen05_commit": ptx.count("tcgen05.commit"),
        "tcgen05_ld": ptx.count("tcgen05.ld"),
        "mma_sync": ptx.count("mma.sync"),
        "ttgir_tcgen05_mentions": ttgir.count("tcgen05"),
        "shared_bytes": getattr(metadata, "shared", None),
        "tmem_size": getattr(metadata, "tmem_size", None),
        "metadata": str(metadata),
    }


@torch.no_grad()
def quality(state: torch.Tensor, output: torch.Tensor) -> dict:
    source = state.float()
    square = source @ source
    square = 0.5 * (square + square.mT)
    reference = 1.5 * source - 0.5 * (source @ square)
    reference = 0.5 * (reference + reference.mT)
    error = output.float() - reference
    return {
        "finite": bool(torch.isfinite(output).all().item()),
        "max_abs_vs_fp32": float(error.abs().max()),
        "mean_abs_vs_fp32": float(error.abs().mean()),
        "rms_vs_fp32": float(error.square().mean().sqrt()),
        "reference_max_abs": float(reference.abs().max()),
    }


@torch.no_grad()
def run_batch(batch: int, seed: int) -> dict:
    state = sign_input(batch, seed)
    square = torch.empty_like(state)
    output = torch.empty_like(state)
    step_launch(state, square, output)
    torch.cuda.synchronize()

    compiled_square = sub._e202_n352_symmetric_square_kernel.warmup(
        state,
        square,
        n=N,
        block=64,
        grid=(batch, GRID_TILES, 1),
        num_warps=4,
        num_stages=1,
    )
    compiled_update = sub._e202_n352_symmetric_sign_update_kernel.warmup(
        state,
        square,
        output,
        n=N,
        block=64,
        alpha=1.5,
        grid=(batch, GRID_TILES, 1),
        num_warps=4,
        num_stages=1,
    )
    return {
        "batch": batch,
        "state_shape": list(state.shape),
        "state_dtype": str(state.dtype),
        "square": timing(lambda: square_launch(state, square)),
        "update_epilogue": timing(
            lambda: update_launch(state, square, output)
        ),
        "complete_step": timing(lambda: step_launch(state, square, output)),
        "quality": quality(state, output),
        "compile": {
            "square": instruction_counts(compiled_square),
            "update": instruction_counts(compiled_update),
        },
    }


def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    result = {
        "experiment": "E1008a production n352 one-step baseline",
        "source_sha256": observed,
        "default_queue_only": True,
        "cases": {
            "batch40": run_batch(40, 123456),
            "batch60": run_batch(60, 780007),
        },
        "source_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
