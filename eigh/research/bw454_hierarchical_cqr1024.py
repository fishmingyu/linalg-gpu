"""BW454: hierarchical owned rank-1024 CholeskyQR for dense2048.

The production large-row route factors each 1024x1024 Gram with the backend
POTRF, then applies its dense lower triangle through the four-panel owned
right solve.  This research-only candidate keeps the same block CholeskyQR2
mathematics but represents the factor as two already-validated owned n512
factors plus their 512x512 coupling block::

    L00 = chol(G00)
    L10 = G10 L00^-T
    L11 = chol(G11 - L10 L10^T)

Both factor application and the tall RHS solve reuse production's n512
factor/solve kernels.  There are no extra streams and ``submission.py`` is
never edited.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from pathlib import Path
from typing import Any, Iterator

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
SPEC = ("dense2048", 8, 2048, 1, 224466, "dense")
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173)
ORIGINAL_CQR = sub.cholesky_orthonormalize


@torch.no_grad()
def factor512_with_scale(
    gram: torch.Tensor, diagonal_scale: torch.Tensor, ridge: float
):
    """Production n512 block factor with the parent n1024 ridge scale."""
    l00 = sub._e084_potrf256_strided(
        gram,
        diagonal_scale,
        leading_dimension=512,
        row_offset=0,
        column_offset=0,
        ridge=ridge,
    )
    l10 = sub._e084_trsm256_simt_strided(
        gram,
        l00,
        source_rows=512,
        source_columns=512,
        row_offset=256,
        column_offset=0,
        rows=256,
    )
    schur = torch.baddbmm(
        gram[:, 256:, 256:], l10, l10.mT, beta=1.0, alpha=-1.0
    )
    l11 = sub._e084_potrf256_strided(
        schur,
        diagonal_scale,
        leading_dimension=256,
        row_offset=0,
        column_offset=0,
        ridge=ridge,
    )
    return l00, l10, l11


@torch.no_grad()
def factor1024(gram: torch.Tensor, diagonal_scale: torch.Tensor, ridge: float):
    left = factor512_with_scale(gram[:, :512, :512].contiguous(), diagonal_scale, ridge)
    coupling = sub._e084_solve512(gram[:, 512:, :512].contiguous(), left)
    schur = torch.baddbmm(
        gram[:, 512:, 512:], coupling, coupling.mT, beta=1.0, alpha=-1.0
    )
    right = factor512_with_scale(schur, diagonal_scale, ridge)
    return left, coupling, right


@torch.no_grad()
def solve1024(matrix: torch.Tensor, factors) -> torch.Tensor:
    left_factor, coupling, right_factor = factors
    left = sub._e084_solve512(matrix[:, :, :512].contiguous(), left_factor)
    residual = torch.baddbmm(
        matrix[:, :, 512:], left, coupling.mT, beta=1.0, alpha=-1.0
    )
    right = sub._e084_solve512(residual, right_factor)
    return torch.cat((left, right), dim=-1)


@torch.no_grad()
def hierarchical_cqr1024(matrix: torch.Tensor, **kwargs) -> torch.Tensor:
    if matrix.shape[-1] != 1024:
        return ORIGINAL_CQR(matrix, **kwargs)
    passes = int(kwargs.get("passes", 2))
    ridge = float(kwargs.get("ridge", 1.0e-5))
    final_ridge = float(kwargs.get("final_ridge", 1.0e-8))
    gram_precision = kwargs.get("gram_precision", "highest")
    result = matrix
    for pass_index in range(passes):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(gram_precision)
        gram = result.mT @ result
        torch.set_float32_matmul_precision(previous)
        diagonal_scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
        pass_ridge = ridge if pass_index == 0 else min(ridge, final_ridge)
        result = solve1024(
            result, factor1024(gram, diagonal_scale, pass_ridge)
        )
    return result


@contextlib.contextmanager
def patched() -> Iterator[None]:
    original = sub.cholesky_orthonormalize
    sub.cholesky_orthonormalize = hierarchical_cqr1024
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = original


def matrix_for(declared_seed: int = SPEC[4]) -> torch.Tensor:
    _, batch, n, cond, _, case = SPEC
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared_seed), case
    )


@torch.no_grad()
def call(matrix: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(matrix)
    with patched():
        return sub.custom_kernel(matrix)


def elapsed(matrix: torch.Tensor, candidate: bool) -> float:
    clear_l2_cache()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = call(matrix, candidate)
    end.record()
    end.synchronize()
    duration = start.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def checker(matrix: torch.Tensor) -> dict[str, Any]:
    try:
        output = call(matrix, True)
        good, message = check_implementation(matrix, output)
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        return {"passed": False, "message": "candidate raised", "error": repr(error)}


@torch.no_grad()
def paired(matrix: torch.Tensor, pairs: int) -> dict[str, Any]:
    call(matrix, False)
    call(matrix, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            name = "candidate" if candidate else "production"
            sample = elapsed(matrix, candidate)
            samples[name].append(sample)
            local[name] = sample
        deltas.append(local["candidate"] - local["production"])
        print(pair, local, flush=True)
    baseline = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "production_median_ms": baseline,
        "candidate_median_ms": candidate,
        "speedup": baseline / candidate,
        "reduction_percent": 100.0 * (1.0 - candidate / baseline),
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@torch.no_grad()
def evaluate(pairs: int) -> dict[str, Any]:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW454 requires the default CUDA stream")
    matrix = matrix_for()
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "hierarchical_owned_rank1024_choleskyqr2",
        "actual_seed": benchmark_input_seed(SPEC[4]),
        "checker": checker(matrix),
        "timing": paired(matrix, pairs),
        "rotations": [],
        "submission_modified": False,
    }
    print("actual checker", result["checker"], flush=True)
    # Correctness rotations are useful even when timing misses the gate: they
    # distinguish a performance closure from a fragile numerical closure.
    for global_seed in ROTATION_GLOBAL_SEEDS:
        declared = _combine(SPEC[4], global_seed)
        local = matrix_for(declared)
        checked = checker(local)
        result["rotations"].append(
            {
                "global_seed": global_seed,
                "declared_seed": declared,
                "actual_seed": benchmark_input_seed(declared),
                "checker": checked,
            }
        )
        print("rotation", global_seed, checked["passed"], flush=True)
        del local
    result["decision"] = (
        "promote for wider parent validation"
        if result["checker"]["passed"]
        and all(row["checker"]["passed"] for row in result["rotations"])
        and result["timing"]["speedup"] >= 1.01
        else "close: checker or one-percent parent gate failed"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=11)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw454_hierarchical_cqr1024.json",
    )
    args = parser.parse_args()
    if args.pairs < 7:
        raise ValueError("BW454 requires at least seven cold pairs")
    result = evaluate(args.pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "timing": result["timing"]}, indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
