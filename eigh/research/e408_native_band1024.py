"""Cost closure for the native-band subgroup in mixed n1024.

The actual benchmark seed contains eleven matrices that are already symmetric
bandwidth-32.  This script deliberately skips dense-to-band reduction and
compares:

* the historical E227 prototype chase / twisted solve / scalar replay;
* E299 cluster reduction + E300 twisted solve + E301 sparse-WY replay.

The relevant economic budget is not the standalone system EVD time for the
eleven rows.  It is ``system_exact35 - system_exact_without_band24`` because
removing the subgroup reduces the batch efficiency of the remaining system
call.  A specialist slower than that marginal saving is rejected before any
mixed-parent experiment.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any, Callable

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.prototype_exact1024 import (
    band32_backtransform_tiled as historical_replay,
    band32_to_tridiagonal as historical_reduce_single,
    band32_to_tridiagonal_cluster as historical_reduce_cluster,
    tridiag_twisted as historical_tri_solve,
)
from research.e299_band32_n1024_reduction import reduce as modern_reduce
from research.e300_exact1024_band32 import tridiag_solve as modern_tri_solve
from research.e301_sparse_wy1024 import sparse_replay as modern_sparse_replay
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)


def timed(
    function: Callable[[], Any], *, repeats: int, warmup: int = 2
) -> tuple[float, list[float], Any]:
    output = None
    for _ in range(warmup):
        output = function()
        del output
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
    return statistics.median(samples), samples, output


def system_eigh(matrix: torch.Tensor):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


@torch.no_grad()
def historical_full(
    matrix: torch.Tensor, *, cluster: int, replay_cols: int
):
    if cluster == 1:
        tridiagonal, reflectors = historical_reduce_single(matrix)
    else:
        tridiagonal, reflectors = historical_reduce_cluster(
            matrix, cluster_size=cluster
        )
    vectors, values = historical_tri_solve(tridiagonal)
    vectors = historical_replay(
        vectors,
        reflectors,
        cols=replay_cols,
        threads=128 if replay_cols == 4 else 256,
    )
    return vectors, values


@torch.no_grad()
def modern_full(matrix: torch.Tensor, *, cluster: int, steps: int = 24):
    tridiagonal, reflectors = modern_reduce(matrix, cluster)
    vectors, values = modern_tri_solve(tridiagonal, steps=steps)
    vectors = modern_sparse_replay(vectors, reflectors)
    return vectors, values


def record_timing(function: Callable[[], Any], repeats: int) -> dict[str, Any]:
    median, samples, output = timed(function, repeats=repeats)
    return {"median_ms": median, "samples_ms": samples, "output": output}


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--json-out", type=Path,
        default=Path("results/e408_native_band1024.json"),
    )
    args = parser.parse_args()

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    expected_band = labels == ref._MIXED_PROFILES.index("band")
    inferred_band = sub.mixed_profile_masks(data)["band"]
    route_flags, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    repeated = repeated & ~dense
    exact = ~(dense | repeated)
    exact_without_band = exact & ~expected_band
    matrix = data[expected_band].contiguous()

    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "route_flags": int(route_flags),
        "counts": {
            "band_expected": int(expected_band.sum()),
            "band_inferred": int(inferred_band.sum()),
            "exact": int(exact.sum()),
            "exact_without_band": int(exact_without_band.sum()),
        },
        "band_mask_matches": bool(torch.equal(expected_band, inferred_band)),
    }
    print(json.dumps(result, indent=2), flush=True)

    # Establish the only budget relevant to a sequential subgroup specialist.
    exact35 = record_timing(
        lambda: system_eigh(data[exact].contiguous()), args.repeats
    )
    exact24 = record_timing(
        lambda: system_eigh(data[exact_without_band].contiguous()),
        args.repeats,
    )
    result["system_budget"] = {
        "exact35_ms": exact35["median_ms"],
        "exact35_samples_ms": exact35["samples_ms"],
        "exact_without_band24_ms": exact24["median_ms"],
        "exact_without_band24_samples_ms": exact24["samples_ms"],
        "marginal_budget_ms": (
            exact35["median_ms"] - exact24["median_ms"]
        ),
    }
    del exact35["output"], exact24["output"]
    print(f"system_budget={result['system_budget']}", flush=True)

    # Historical E227: sweep only the choices exposed by that prototype and
    # use the fastest measured phase choices for the complete/checker run.
    historical_reductions: dict[int, dict[str, Any]] = {}
    historical_outputs: dict[int, Any] = {}
    for cluster in (1, 2, 4, 8, 16):
        function = (
            (lambda: historical_reduce_single(matrix))
            if cluster == 1
            else (
                lambda c=cluster: historical_reduce_cluster(
                    matrix, cluster_size=c
                )
            )
        )
        try:
            timing = record_timing(function, args.repeats)
            historical_outputs[cluster] = timing.pop("output")
            historical_reductions[cluster] = timing
            print(f"historical reduce c{cluster}: {timing}", flush=True)
        except Exception as error:
            historical_reductions[cluster] = {"error": repr(error)}
    valid_historical_clusters = [
        cluster for cluster, timing in historical_reductions.items()
        if "median_ms" in timing
    ]
    best_historical_cluster = min(
        valid_historical_clusters,
        key=lambda cluster: historical_reductions[cluster]["median_ms"],
    )
    historical_tri, historical_reflectors = historical_outputs[
        best_historical_cluster
    ]
    historical_solve = record_timing(
        lambda: historical_tri_solve(historical_tri), args.repeats
    )
    historical_vectors, historical_values = historical_solve.pop("output")
    historical_replays: dict[int, dict[str, Any]] = {}
    historical_replay_outputs: dict[int, torch.Tensor] = {}
    for cols in (4, 8, 16, 32):
        timing = record_timing(
            lambda c=cols: historical_replay(
                historical_vectors,
                historical_reflectors,
                cols=c,
                threads=128 if c == 4 else 256,
            ),
            args.repeats,
        )
        historical_replay_outputs[cols] = timing.pop("output")
        historical_replays[cols] = timing
        print(f"historical replay c{cols}: {timing}", flush=True)
    best_historical_cols = min(
        historical_replays,
        key=lambda cols: historical_replays[cols]["median_ms"],
    )
    historical_phase_subtotal = (
        historical_reductions[best_historical_cluster]["median_ms"]
        + historical_solve["median_ms"]
        + historical_replays[best_historical_cols]["median_ms"]
    )
    historical_complete = record_timing(
        lambda: historical_full(
            matrix,
            cluster=best_historical_cluster,
            replay_cols=best_historical_cols,
        ),
        args.repeats,
    )
    historical_complete_output = historical_complete.pop("output")
    historical_check = check_implementation(
        matrix, historical_complete_output
    )
    result["historical_e227"] = {
        "reductions": historical_reductions,
        "best_cluster": best_historical_cluster,
        "tri_solve": historical_solve,
        "replays": historical_replays,
        "best_replay_cols": best_historical_cols,
        "phase_subtotal_ms": historical_phase_subtotal,
        "complete": historical_complete,
        "checker": historical_check,
    }
    print(f"historical closure={result['historical_e227']}", flush=True)

    # Modern chain.  E299 has three schedule variants; retain the fastest
    # measured one, then use exactly that variant in the complete timing.
    modern_reductions: dict[int, dict[str, Any]] = {}
    modern_outputs: dict[int, Any] = {}
    for cluster in (8, 84, 16):
        try:
            timing = record_timing(
                lambda c=cluster: modern_reduce(matrix, c), args.repeats
            )
            modern_outputs[cluster] = timing.pop("output")
            modern_reductions[cluster] = timing
            print(f"modern reduce c{cluster}: {timing}", flush=True)
        except Exception as error:
            modern_reductions[cluster] = {"error": repr(error)}
    valid_modern_clusters = [
        cluster for cluster, timing in modern_reductions.items()
        if "median_ms" in timing
    ]
    best_modern_cluster = min(
        valid_modern_clusters,
        key=lambda cluster: modern_reductions[cluster]["median_ms"],
    )
    modern_tri, modern_reflectors = modern_outputs[best_modern_cluster]
    modern_solve = record_timing(
        lambda: modern_tri_solve(modern_tri, steps=24), args.repeats
    )
    modern_vectors, modern_values = modern_solve.pop("output")
    modern_replay = record_timing(
        lambda: modern_sparse_replay(modern_vectors, modern_reflectors),
        args.repeats,
    )
    modern_replay_output = modern_replay.pop("output")
    modern_phase_output = (modern_replay_output, modern_values)
    modern_phase_check = check_implementation(matrix, modern_phase_output)
    modern_phase_subtotal = (
        modern_reductions[best_modern_cluster]["median_ms"]
        + modern_solve["median_ms"]
        + modern_replay["median_ms"]
    )
    modern_complete = record_timing(
        lambda: modern_full(
            matrix, cluster=best_modern_cluster, steps=24
        ),
        args.repeats,
    )
    modern_complete_output = modern_complete.pop("output")
    modern_complete_check = check_implementation(
        matrix, modern_complete_output
    )
    result["modern_e299_e301"] = {
        "reductions": modern_reductions,
        "best_cluster": best_modern_cluster,
        "tri_solve_s24": modern_solve,
        "sparse_replay": modern_replay,
        "phase_subtotal_ms": modern_phase_subtotal,
        "phase_output_checker": modern_phase_check,
        "complete": modern_complete,
        "complete_checker": modern_complete_check,
    }
    print(f"modern closure={result['modern_e299_e301']}", flush=True)

    budget = result["system_budget"]["marginal_budget_ms"]
    viable = []
    if historical_check[0] and historical_complete["median_ms"] < budget:
        viable.append(("historical", historical_complete["median_ms"]))
    if modern_complete_check[0] and modern_complete["median_ms"] < budget:
        viable.append(("modern", modern_complete["median_ms"]))
    best_specialist = min(viable, key=lambda item: item[1]) if viable else None
    result["decision"] = {
        "viable_specialists": viable,
        "best": best_specialist,
        "projected_net_saving_ms": (
            budget - best_specialist[1] if best_specialist else None
        ),
    }
    if best_specialist is None:
        result["decision"]["parent"] = (
            "skipped: no correct specialist fits marginal system budget"
        )
    elif budget - best_specialist[1] < 2.0:
        result["decision"]["parent"] = (
            "skipped: projected net saving is below 2 ms promotion gate"
        )
    else:
        # Parent integration requires an additional production-quality band
        # classifier/scatter path.  Record the promotion explicitly rather
        # than silently benchmarking with generator labels.
        result["decision"]["parent"] = (
            "promoted: run a classifier-based mixed parent A/B next"
        )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
