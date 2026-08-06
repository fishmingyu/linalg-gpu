"""Feasibility screen for E393 block-Jacobi on mixed1024 exact rows.

The experiment is intentionally gated.  It scans small actual-seed profile
subgroups first and only evaluates exact35 / the complete mixed parent when a
single configuration passes every sampled profile below 55 ms.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path
from typing import Callable

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e393_block_jacobi1024 import block_jacobi
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
PROFILES = ("spectrum", "psd", "band", "rankdef", "nearrank")


def timed(call: Callable[[], object], repeats: int) -> tuple[float, list[float], object]:
    call()
    torch.cuda.synchronize()
    samples: list[float] = []
    output = None
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = call()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


def relative_offdiag(matrix: torch.Tensor) -> dict[str, object]:
    diagonal = torch.diag_embed(matrix.diagonal(dim1=-2, dim2=-1))
    relative = (
        (matrix - diagonal).square().sum(dim=(-2, -1)).sqrt()
        / matrix.square().sum(dim=(-2, -1)).sqrt().clamp_min(1.0e-30)
    )
    return {
        "values": [float(value) for value in relative.cpu()],
        "max": float(relative.max().item()),
        "median": float(relative.median().item()),
    }


def scaled_from_message(message: str) -> float | None:
    matches = re.findall(r"scaled(?:_eigen_residual)?=([0-9.eE+\-]+)", message)
    return float(matches[0]) if matches else None


@torch.no_grad()
def run_configuration(
    matrix: torch.Tensor,
    *,
    sweeps: int,
    owned: bool,
    origin_preserving: bool,
    repeats: int,
) -> dict[str, object]:
    call = lambda: block_jacobi(
        matrix,
        sweeps=sweeps,
        owned=owned,
        origin_preserving=origin_preserving,
        precision="highest",
        dense_actions=False,
        block=128,
    )
    median, samples, output = timed(call, repeats)
    vectors, values, reduced = output
    good, message = check_implementation(matrix, (vectors, values))
    return {
        "batch": int(matrix.shape[0]),
        "block": 128,
        "sweeps": sweeps,
        "owned_local": owned,
        "origin_preserving": origin_preserving,
        "median_ms": median,
        "samples_ms": samples,
        "relative_offdiag": relative_offdiag(reduced),
        "correct": good,
        "checker": message,
        "checker_scaled": scaled_from_message(message),
    }


def partition_masks(data: torch.Tensor):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    repeated = repeated & ~dense
    exact = ~(dense | repeated)
    return dense, repeated, exact, stats


@torch.no_grad()
def mixed_parent_candidate(
    data: torch.Tensor,
    *,
    sweeps: int,
    origin_preserving: bool,
):
    dense, repeated, exact, _ = partition_masks(data)
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device, dtype=data.dtype)
    if bool(dense.any().item()):
        dense_vectors, dense_values = sub._dense_1024_specialized(
            data[dense].contiguous(), low_precision_sign=True
        )
        vectors[dense], values[dense] = dense_vectors, dense_values
    if bool(repeated.any().item()):
        repeated_data = data[repeated].contiguous()
        repeated_vectors, repeated_values = sub.mixed_repeated_krylov_eigh(
            repeated_data, seed_width=112
        )
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        eye = torch.eye(1024, device=data.device).expand(
            repeated_data.shape[0], -1, -1
        )
        repeated_vectors = 0.5 * repeated_vectors @ (
            3.0 * eye - repeated_vectors.mT @ repeated_vectors
        )
        torch.set_float32_matmul_precision(previous)
        vectors[repeated], values[repeated] = repeated_vectors, repeated_values
    if bool(exact.any().item()):
        exact_vectors, exact_values, _ = block_jacobi(
            data[exact].contiguous(),
            sweeps=sweeps,
            owned=True,
            origin_preserving=origin_preserving,
            precision="highest",
            dense_actions=False,
            block=128,
        )
        vectors[exact], values[exact] = exact_vectors, exact_values
    return vectors, values


def paired_parent(
    data: torch.Tensor,
    *,
    sweeps: int,
    origin_preserving: bool,
    pairs: int,
) -> dict[str, object]:
    baseline = lambda: sub.custom_kernel(data)
    candidate = lambda: mixed_parent_candidate(
        data,
        sweeps=sweeps,
        origin_preserving=origin_preserving,
    )
    baseline()
    candidate()
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else (
            "candidate",
            "production",
        )
        for name in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = baseline() if name == "production" else candidate()
            end.record()
            end.synchronize()
            samples[name].append(begin.elapsed_time(end))
    output = candidate()
    good, message = check_implementation(data, output)
    base_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    return {
        "samples_ms": samples,
        "production_median_ms": base_median,
        "candidate_median_ms": candidate_median,
        "speedup": base_median / candidate_median,
        "correct": good,
        "checker": message,
    }


def evaluate(limit: int, repeats: int, parent_pairs: int) -> dict[str, object]:
    mixed = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    profile_counts = {
        profile: int((labels == index).sum())
        for index, profile in enumerate(ref._MIXED_PROFILES)
    }
    samples = {
        profile: mixed[
            labels == ref._MIXED_PROFILES.index(profile)
        ][:limit].contiguous()
        for profile in PROFILES
    }
    result: dict[str, object] = {
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "profile_counts": profile_counts,
        "sample_limit": limit,
        "block": 128,
    }

    # System local EVD is tested once.  If one sweep is already >34 ms, the
    # requested two-sweep candidate necessarily exceeds the 68 ms early-stop
    # ceiling before accounting for any additional convergence work.
    spectrum_one = samples["spectrum"][:1]
    system_screen = []
    for origin in (False, True):
        record = run_configuration(
            spectrum_one,
            sweeps=1,
            owned=False,
            origin_preserving=origin,
            repeats=repeats,
        )
        system_screen.append(record)
        print("system_screen", record, flush=True)
    projected_two_sweep = 2.0 * min(
        float(record["median_ms"]) for record in system_screen
    )
    result["system_local"] = {
        "screen": system_screen,
        "projected_two_sweep_ms": projected_two_sweep,
        "decision": (
            "early stop: projected two sweeps exceed 68 ms"
            if projected_two_sweep > 68.0
            else "continue"
        ),
    }

    owned_scan: dict[str, list[dict[str, object]]] = {}
    for profile in PROFILES:
        records = []
        for sweeps in (1, 2, 3):
            for origin in (False, True):
                record = run_configuration(
                    samples[profile],
                    sweeps=sweeps,
                    owned=True,
                    origin_preserving=origin,
                    repeats=repeats,
                )
                records.append(record)
                print(profile, record, flush=True)
        owned_scan[profile] = records
    result["owned_scan"] = owned_scan

    qualifying: list[tuple[int, bool]] = []
    for sweeps in (1, 2, 3):
        for origin in (False, True):
            selected = [
                next(
                    record
                    for record in owned_scan[profile]
                    if record["sweeps"] == sweeps
                    and record["origin_preserving"] == origin
                )
                for profile in PROFILES
            ]
            if all(
                bool(record["correct"])
                and float(record["median_ms"]) < 55.0
                for record in selected
            ):
                qualifying.append((sweeps, origin))
    result["small_sample_qualifying"] = [
        {"sweeps": sweeps, "origin_preserving": origin}
        for sweeps, origin in qualifying
    ]
    if not qualifying:
        result["decision"] = (
            "kill: no block128 owned configuration was correct on every "
            "priority profile within three sweeps"
        )
        return result

    # Prefer the fewest sweeps, then origin-preserving off when both pass.
    sweeps, origin = min(qualifying)
    _, _, exact, _ = partition_masks(mixed)
    exact_data = mixed[exact].contiguous()
    if exact_data.shape[0] != 35:
        raise RuntimeError(f"expected exact35, got {exact_data.shape[0]}")
    exact_record = run_configuration(
        exact_data,
        sweeps=sweeps,
        owned=True,
        origin_preserving=origin,
        repeats=repeats,
    )
    result["exact35"] = exact_record
    print("exact35", exact_record, flush=True)
    if not bool(exact_record["correct"]) or float(exact_record["median_ms"]) >= 55.0:
        result["decision"] = "kill: promoted small-sample configuration failed exact35"
        return result

    result["mixed_parent"] = paired_parent(
        mixed,
        sweeps=sweeps,
        origin_preserving=origin,
        pairs=parent_pairs,
    )
    result["decision"] = "mixed parent evaluated"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--parent-pairs", type=int, default=4)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "e406_block_jacobi1024_eval.json",
    )
    args = parser.parse_args()
    result = {
        "device": torch.cuda.get_device_name(),
        **evaluate(args.limit, args.repeats, args.parent_pairs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
