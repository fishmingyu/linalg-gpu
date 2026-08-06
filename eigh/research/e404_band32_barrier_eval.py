"""Close or promote the E368/E369 n512 band32 barrier experiments.

Research only: this script never edits ``submission.py``.  It benchmarks the
actual 51-matrix band subgroup from the mixed512 leaderboard seed, checks the
active reflector vectors modulo their irrelevant Householder sign, and only
patches parents in-process when an isolated candidate is at least 5% faster.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from pathlib import Path
from typing import Callable, Iterator

import torch

import submission as sub
from reference import check_implementation, generate_input
from research import e368_band512_named_barrier as e368
from research import e369_band512_recompute_scalar as e369
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def production(matrix: torch.Tensor):
    return sub._e214_band32_to_tridiagonal_n512(matrix)


@torch.no_grad()
def named_barrier(matrix: torch.Tensor):
    return e368.reduce(matrix)


@torch.no_grad()
def recompute(matrix: torch.Tensor):
    return e369.reduce(matrix, False)


@torch.no_grad()
def recompute_named(matrix: torch.Tensor):
    return e369.reduce(matrix, True)


VARIANTS: dict[str, Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]] = {
    "production": production,
    "named_barrier": named_barrier,
    "recompute": recompute,
    "recompute_named": recompute_named,
}


def mixed_band51() -> torch.Tensor:
    matrix = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    mask = sub.mixed_profile_masks(matrix)["band"]
    band = matrix[mask].contiguous()
    if band.shape[0] != 51:
        raise RuntimeError(f"expected actual mixed band51, got {band.shape[0]}")
    return band


def active_reflector_vectors() -> torch.Tensor:
    """Mask [column,block] vectors consumed by sparse-WY replay."""
    active = torch.zeros((512, 16), device="cuda", dtype=torch.bool)
    for column in range(510):
        block_count = (512 - column - 2 + 31) // 32
        active[column, :block_count] = True
    return active


@torch.no_grad()
def numerical_comparison(
    reference: tuple[torch.Tensor, torch.Tensor],
    candidate: tuple[torch.Tensor, torch.Tensor],
    active: torch.Tensor,
) -> dict[str, float | bool]:
    reference_tri, reference_reflectors = reference
    candidate_tri, candidate_reflectors = candidate
    tri_difference = (candidate_tri - reference_tri).abs()

    # Only lanes 0:32 of an active vector are consumed.  A Householder vector
    # and its negation define the same reflector, so align each candidate by
    # the dot-product sign before reporting its meaningful error.
    reference_vectors = reference_reflectors[..., :32]
    candidate_vectors = candidate_reflectors[..., :32]
    dot = (reference_vectors * candidate_vectors).sum(dim=-1)
    sign = torch.where(dot < 0.0, -1.0, 1.0)
    aligned = candidate_vectors * sign[..., None]
    reflector_difference = (aligned - reference_vectors).abs()[:, active]

    return {
        "tri_exact": bool(torch.equal(candidate_tri, reference_tri)),
        "tri_max_abs": float(tri_difference.max().item()),
        "tri_mean_abs": float(tri_difference.mean().item()),
        "reflector_sign_aligned_max_abs": float(
            reflector_difference.max().item()
        ),
        "reflector_sign_aligned_mean_abs": float(
            reflector_difference.mean().item()
        ),
        "finite": bool(
            torch.isfinite(candidate_tri).all().item()
            and torch.isfinite(candidate_vectors[:, active]).all().item()
        ),
    }


def elapsed(call: Callable[[], object]) -> tuple[float, object]:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def paired_benchmark(
    baseline: Callable[[], object],
    candidate: Callable[[], object],
    pairs: int,
) -> dict[str, object]:
    baseline()
    candidate()
    baseline()
    candidate()
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {"production": [], "candidate": []}
    # AB/BA alternation cancels slow drift without randomizing the cache state.
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else (
            "candidate",
            "production",
        )
        for name in order:
            duration, _ = elapsed(baseline if name == "production" else candidate)
            samples[name].append(duration)
    base_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_deltas = [
        candidate_time - baseline_time
        for baseline_time, candidate_time in zip(
            samples["production"], samples["candidate"]
        )
    ]
    return {
        "samples_ms": samples,
        "production_median_ms": base_median,
        "candidate_median_ms": candidate_median,
        "median_delta_ms": candidate_median - base_median,
        "median_paired_delta_ms": statistics.median(paired_deltas),
        "speedup": base_median / candidate_median,
    }


@contextlib.contextmanager
def patched_reduction(reduction) -> Iterator[None]:
    original = sub._e214_band32_to_tridiagonal_n512
    sub._e214_band32_to_tridiagonal_n512 = reduction
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = original


@torch.no_grad()
def parent_call(matrix: torch.Tensor, reduction=None):
    if reduction is None:
        return sub.custom_kernel(matrix)
    with patched_reduction(reduction):
        return sub.custom_kernel(matrix)


def parent_benchmark(
    label: str,
    matrix: torch.Tensor,
    reduction,
    pairs: int,
) -> dict[str, object]:
    timing = paired_benchmark(
        lambda: parent_call(matrix),
        lambda: parent_call(matrix, reduction),
        pairs,
    )
    output = parent_call(matrix, reduction)
    good, message = check_implementation(matrix, output)
    timing.update({"correct": good, "check": message})
    print(label, timing, flush=True)
    return timing


def evaluate(pairs: int, parent_pairs: int) -> dict[str, object]:
    band = mixed_band51()
    active = active_reflector_vectors()

    # Force all three research kernels to compile before any measurements.
    outputs = {name: call(band) for name, call in VARIANTS.items()}
    torch.cuda.synchronize()
    numerical = {
        name: numerical_comparison(outputs["production"], output, active)
        for name, output in outputs.items()
        if name != "production"
    }
    for name, record in numerical.items():
        print(name, "numerical", record, flush=True)

    isolated: dict[str, object] = {}
    for name in ("named_barrier", "recompute", "recompute_named"):
        record = paired_benchmark(
            lambda: production(band),
            lambda call=VARIANTS[name]: call(band),
            pairs,
        )
        isolated[name] = record
        print(name, "isolated", record, flush=True)

    valid_winners = [
        name
        for name, record in isolated.items()
        if float(record["speedup"]) >= 1.05
        and bool(numerical[name]["finite"])
        and float(numerical[name]["tri_max_abs"]) <= 1.0e-5
        and float(numerical[name]["reflector_sign_aligned_max_abs"]) <= 1.0e-4
    ]
    result: dict[str, object] = {
        "input": {
            "declared_seed": 770001,
            "actual_seed": benchmark_input_seed(770001),
            "batch": int(band.shape[0]),
        },
        "numerical": numerical,
        "isolated": isolated,
        "promotion_threshold": 1.05,
        "promoted": valid_winners,
    }
    if not valid_winners:
        result["decision"] = "kill: no isolated candidate reached 5%"
        return result

    winner = max(valid_winners, key=lambda name: float(isolated[name]["speedup"]))
    reduction = VARIANTS[winner]
    mixed = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    dense2048 = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    result["winner"] = winner
    result["parents"] = {
        "mixed512": parent_benchmark(
            "mixed512", mixed, reduction, parent_pairs
        ),
        "dense2048": parent_benchmark(
            "dense2048", dense2048, reduction, parent_pairs
        ),
    }
    result["decision"] = "parent evaluated after isolated >=5%"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=18)
    parser.add_argument("--parent-pairs", type=int, default=6)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "e404_band32_barrier_eval.json",
    )
    args = parser.parse_args()
    result = {
        "device": torch.cuda.get_device_name(),
        **evaluate(args.pairs, args.parent_pairs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
