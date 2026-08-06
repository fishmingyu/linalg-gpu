"""E1646: quantitative rejection of coarse Newton refinement and BTF entry."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks
from research.e1634_dense_solver_on_band import raw_dense_solver
from utils import clear_l2_cache


def timed(function, repeats=7):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    _, _, _, band, _ = prepare_band(exact_data)

    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    tri_vectors, _ = sub._e549_tridiag_solve1024(tridiagonal)
    timings = {
        "coarse_recursive_solver": timed(
            lambda: raw_dense_solver(
                band, low_precision_sign=True, pure_dense_assets=True
            )
        ),
        "band_to_tridiagonal_chase": timed(
            lambda: sub._e549_band32_to_tridiagonal_n1024(band)
        ),
        "tridiagonal_eigensolve": timed(
            lambda: sub._e549_tridiag_solve1024(tridiagonal)
        ),
        "sparse_reflector_replay": timed(
            lambda: sub._e549_sparse_wy1024_replay(tri_vectors, reflectors)
        ),
    }
    reliable_eigenvalue_path = (
        timings["band_to_tridiagonal_chase"]["median_ms"]
        + timings["tridiagonal_eigensolve"]["median_ms"]
    )

    error_map = json.loads(
        (ROOT / "results/e1645_coarse_band_error_map.json").read_text()
    )
    rows = error_map["rows"]
    report = {
        "experiment": "E1646 coarse refinement and BTF feasibility floor",
        "shape": list(band.shape),
        "timings": timings,
        "reliable_eigenvalue_path_ms": reliable_eigenvalue_path,
        "promotion_budget_ms": 15.0,
        "coarse_geometry": {
            "minimum_root_split_cosine": min(
                row["root_split_min_cosine"] for row in rows
            ),
            "maximum_root_split_min_cosine": max(
                row["root_split_min_cosine"] for row in rows
            ),
            "minimum_relative_residual": min(
                row["coarse_residual_fro_relative"] for row in rows
            ),
            "maximum_relative_residual": max(
                row["coarse_residual_fro_relative"] for row in rows
            ),
            "minimum_max_relative_eigenvalue_error": min(
                row["coarse_value_max_relative_error"] for row in rows
            ),
            "maximum_max_relative_eigenvalue_error": max(
                row["coarse_value_max_relative_error"] for row in rows
            ),
            "minimum_sylvester_max_abs": min(
                row["sylvester_max_abs_gap1e5"] for row in rows
            ),
            "maximum_sylvester_max_abs": max(
                row["sylvester_max_abs_gap1e5"] for row in rows
            ),
        },
        "decision": {
            "coarse_newton": "reject: coarse invariant subspaces are outside the local convergence basin",
            "btf_with_reliable_values": "reject: eigenvalue-only path already exceeds the total budget",
            "btf_with_coarse_values": "reject: shifts are not accurate enough to preserve one-to-one eigenvalue targeting",
        },
    }
    path = ROOT / "results/e1646_refinement_btf_floor.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
