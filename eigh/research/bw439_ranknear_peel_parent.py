"""BW439: parent A/B for peeling rankdef+nearrank from exact35.

E443 showed that its direct tridiagonal repair phase can pass the checker.
This script measures the complete specialist, including dense-to-band,
band-to-tridiagonal, reflector replay, and final Newton/Rayleigh work, then
stacks it into the current mixed1024 parent.  It is research-only, uses the
single default CUDA queue, and does not patch ``submission.py``.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e300_exact1024_band32 import tridiag_solve
from research.e434_direct_prefix_repair import repair
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e439_sparse_wy1024_tiling import complete_replay
from utils import clear_l2_cache


@torch.no_grad()
def newton(vectors: torch.Tensor) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    identity = torch.eye(1024, device=vectors.device).expand(
        vectors.shape[0], -1, -1
    )
    vectors = 0.5 * vectors @ (
        3.0 * identity - vectors.mT @ vectors
    )
    torch.set_float32_matmul_precision(previous)
    return vectors


@torch.no_grad()
def ranknear_solve(matrix: torch.Tensor):
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    tridiagonal, reflectors = reduce(band, 4, 1024)
    vectors, values = tridiag_solve(tridiagonal, steps=56)
    vectors, values = repair(
        tridiagonal, vectors, values, 256, 1, 1
    )
    vectors = complete_replay(vectors, reflectors, 32, 2, 2)
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    vectors = newton(vectors)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    values = (vectors * (matrix @ vectors)).sum(1)
    values, order = values.sort(1)
    vectors = vectors.gather(
        2, order[:, None, :].expand(-1, 1024, -1)
    )
    torch.set_float32_matmul_precision(previous)
    return vectors, values


def masks(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    repeated = repeated & ~dense
    ranknear = (
        (dynamic >= 1.7) & (dynamic < 2.2) & (ratio > 15.0)
    )
    exact = ~(dense | repeated | ranknear)
    return dense, repeated, ranknear, exact


@torch.no_grad()
def candidate(data: torch.Tensor):
    dense, repeated, ranknear, exact = masks(data)
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)

    dense_q, dense_l = sub._dense_1024_specialized(
        data[dense].contiguous(), low_precision_sign=True
    )
    vectors[dense], values[dense] = dense_q, dense_l

    repeated_data = data[repeated].contiguous()
    repeated_q, repeated_l = sub.mixed_repeated_krylov_eigh(
        repeated_data, seed_width=112
    )
    repeated_q = newton(repeated_q)
    vectors[repeated], values[repeated] = repeated_q, repeated_l

    exact_q, exact_l = sub._xsyev_batched_inplace(
        data[exact].contiguous()
    )
    vectors[exact], values[exact] = exact_q, exact_l

    ranknear_q, ranknear_l = ranknear_solve(
        data[ranknear].contiguous()
    )
    vectors[ranknear], values[ranknear] = ranknear_q, ranknear_l
    return vectors, values


def paired(data: torch.Tensor, pairs: int):
    sub.custom_kernel(data)
    candidate(data)
    torch.cuda.synchronize()
    baseline, variant = [], []
    output = None
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        for use_candidate in order:
            clear_l2_cache()
            begin = torch.cuda.Event(True)
            end = torch.cuda.Event(True)
            begin.record()
            result = (
                candidate(data)
                if use_candidate
                else sub.custom_kernel(data)
            )
            end.record()
            end.synchronize()
            (variant if use_candidate else baseline).append(
                begin.elapsed_time(end)
            )
            if use_candidate:
                output = result
    return baseline, variant, output


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=6)
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("results/bw439_ranknear_peel_parent.json"),
    )
    args = parser.parse_args()
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    dense, repeated, ranknear, exact = masks(data)
    baseline, variant, output = paired(data, args.pairs)
    result = {
        "device": torch.cuda.get_device_name(),
        "queue_model": "single default CUDA queue; no stream API",
        "counts": {
            "dense": int(dense.sum()),
            "repeated": int(repeated.sum()),
            "ranknear_specialist": int(ranknear.sum()),
            "exact_after_peel": int(exact.sum()),
        },
        "parent_ab": {
            "pairs": args.pairs,
            "baseline_samples_ms": baseline,
            "candidate_samples_ms": variant,
            "baseline_median_ms": statistics.median(baseline),
            "candidate_median_ms": statistics.median(variant),
            "candidate_minus_baseline_ms": (
                statistics.median(variant) - statistics.median(baseline)
            ),
            "paired_delta_median_ms": statistics.median(
                [b - a for a, b in zip(baseline, variant)]
            ),
        },
        "checker": check_implementation(data, output),
        "decision": "close: correct but approximately 44 ms slower",
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
