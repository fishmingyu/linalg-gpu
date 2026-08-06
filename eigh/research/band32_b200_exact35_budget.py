"""Budget audit for the actual mixed1024 exact35 fully-owned B32 route.

This reuses the last numerically closed E444 route and the E455 phase split.
The only bounded B200 candidate is a cluster2/DSM ownership variant of the
largest stage (the B32 chase).  It deliberately does not revisit B16,
block-Jacobi, descriptor-TMA replay, or the failed cluster4 warpgroups.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e300_exact1024_band32 import tridiag_solve
from research.e306_clustered1024_purified import clustered1024
from research.e310_ranknear_repair_budget import repair as repair_ranknear
from research.e434_direct_prefix_repair import repair as repair_prefix
from research.e436_band1024_cluster_thread_sweep import reduce
from research.e439_sparse_wy1024_tiling import complete_replay
from research.e444_mixed1024_tuned_owned import (
    candidate as owned_parent,
    final_newton,
    masks,
)
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
SEED = 770002
PARENT_BUDGET_MS = 49.0


def event():
    return torch.cuda.Event(enable_timing=True)


def elapsed(function):
    clear_l2_cache()
    begin = event()
    end = event()
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def timed(function, repeats: int):
    for _ in range(2):
        function()
    torch.cuda.synchronize()
    samples = [elapsed(function) for _ in range(repeats)]
    return {
        "median_ms": statistics.median(samples),
        "samples_ms": samples,
    }


def paired(a, b, pairs: int):
    for _ in range(3):
        a()
        b()
    torch.cuda.synchronize()
    samples = {"cluster4": [], "cluster2": []}
    deltas = []
    for pair in range(pairs):
        order = (("cluster4", a), ("cluster2", b))
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        deltas.append(local["cluster2"] - local["cluster4"])
    baseline = statistics.median(samples["cluster4"])
    candidate = statistics.median(samples["cluster2"])
    return {
        "pairs": pairs,
        "cluster4_median_ms": baseline,
        "cluster2_median_ms": candidate,
        "improvement_fraction": 1.0 - candidate / baseline,
        "saving_ms": baseline - candidate,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
    }


@torch.no_grad()
def owned31_profile(
    matrix: torch.Tensor,
    ranknear: torch.Tensor,
    psd: torch.Tensor,
    *,
    cluster: int = 4,
    snapshots: bool = False,
):
    marks = [event() for _ in range(8)]
    marks[0].record()
    band, panels = sub.dense_to_band32(
        matrix, precision="tf32x3", save_panels=True
    )
    marks[1].record()
    tridiagonal, reflectors = reduce(band, cluster, 1024)
    marks[2].record()
    vectors, values = tridiag_solve(tridiagonal, steps=42)
    raw_vectors = vectors if snapshots else None
    raw_values = values if snapshots else None
    marks[3].record()

    repaired_q = vectors.clone()
    repaired_l = values.clone()
    if bool(ranknear.any()):
        q, l = repair_ranknear(
            tridiagonal[ranknear].contiguous(),
            vectors[ranknear].contiguous(),
            values[ranknear].contiguous(),
            2,
            2,
        )
        repaired_q[ranknear], repaired_l[ranknear] = q, l
    if bool(psd.any()):
        q, l = repair_prefix(
            tridiagonal[psd].contiguous(),
            vectors[psd].contiguous(),
            values[psd].contiguous(),
            384,
            1,
            2,
        )
        repaired_q[psd], repaired_l[psd] = q, l
    leaf_repaired_q = repaired_q if snapshots else None
    leaf_repaired_l = repaired_l if snapshots else None
    marks[4].record()

    vectors = complete_replay(repaired_q, reflectors, 32, 2, 2)
    marks[5].record()
    vectors = sub.dense_panel_backtransform(
        vectors, panels, precision="highest"
    )
    # The final repair writes selected rows back in-place; preserve the true
    # pre-Newton checkpoint instead of retaining an alias to ``vectors``.
    pre_newton = vectors.clone() if snapshots else None
    marks[6].record()
    if bool(ranknear.any()):
        q, l = final_newton(
            matrix[ranknear].contiguous(), vectors[ranknear].contiguous()
        )
        vectors[ranknear], repaired_l[ranknear] = q, l
    if bool(psd.any()):
        q, l = final_newton(
            matrix[psd].contiguous(), vectors[psd].contiguous()
        )
        vectors[psd], repaired_l[psd] = q, l
    marks[7].record()
    marks[7].synchronize()
    names = (
        "dense_to_band",
        "b32_chase",
        "tridiag_leaf42",
        "leaf_repairs",
        "band_replay",
        "dense_replay",
        "final_newton_repairs",
    )
    phases = {
        name: marks[index].elapsed_time(marks[index + 1])
        for index, name in enumerate(names)
    }
    phases["complete_owned31"] = marks[0].elapsed_time(marks[-1])
    state = None
    if snapshots:
        state = {
            "tridiagonal": tridiagonal,
            "raw_vectors": raw_vectors,
            "raw_values": raw_values,
            "leaf_repaired_vectors": leaf_repaired_q,
            "leaf_repaired_values": leaf_repaired_l,
            "pre_newton_vectors": pre_newton,
        }
    return (vectors, repaired_l), phases, state


@torch.no_grad()
def full_owned_exact35(
    exact35: torch.Tensor,
    local_clustered: torch.Tensor,
    local_ranknear: torch.Tensor,
    local_psd: torch.Tensor,
    *,
    cluster: int = 4,
):
    ordinary = ~local_clustered
    ordinary_output, _, _ = owned31_profile(
        exact35[ordinary].contiguous(),
        local_ranknear[ordinary],
        local_psd[ordinary],
        cluster=cluster,
    )
    clustered_output = clustered1024(
        exact35[local_clustered].contiguous(),
        purification_steps=1,
        cqr_passes=1,
    )
    vectors = torch.empty_like(exact35)
    values = torch.empty(
        exact35.shape[:-1], device=exact35.device, dtype=exact35.dtype
    )
    vectors[ordinary], values[ordinary] = ordinary_output
    vectors[local_clustered], values[local_clustered] = clustered_output
    return vectors, values


def row_metrics(matrix, vectors, values):
    epsn = torch.finfo(torch.float32).eps * matrix.shape[-1]
    scale = matrix.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    eigen = (matrix @ vectors - vectors * values[:, None, :])
    eigen = eigen.abs().sum(dim=1).amax(dim=1) / (epsn * scale)
    identity = torch.eye(matrix.shape[-1], device=matrix.device)
    orth = (vectors.mT @ vectors - identity).abs().sum(dim=1).amax(dim=1)
    orth = orth / epsn
    return eigen, orth


def profile_rows(labels, eigen, orth):
    result = {}
    for index, name in enumerate(ref._MIXED_PROFILES):
        selected = labels == index
        if bool(selected.any()):
            result[name] = {
                "count": int(selected.sum()),
                "scaled_eigen_max": float(eigen[selected].amax()),
                "scaled_orthogonality_max": float(orth[selected].amax()),
            }
    return result


@torch.no_grad()
def main():
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires the default CUDA queue")

    seed = benchmark_input_seed(SEED)
    data = generate_input(60, 1024, 2, seed, "mixed")
    labels = mixed_labels(60, 1024, seed)
    dense, repeated, clustered, exact, ranknear, psd = masks(data)
    exact35_mask = ~(dense | repeated)
    exact35 = data[exact35_mask].contiguous()
    labels35 = labels[exact35_mask]
    local_clustered = clustered[exact35_mask]
    local_ranknear = ranknear[exact35_mask]
    local_psd = psd[exact35_mask]
    exact31 = exact35[~local_clustered].contiguous()
    labels31 = labels35[~local_clustered]
    ranknear31 = local_ranknear[~local_clustered]
    psd31 = local_psd[~local_clustered]

    counts = {
        "dense": int(dense.sum()),
        "repeated": int(repeated.sum()),
        "clustered": int(clustered.sum()),
        "owned_b32": int(exact.sum()),
        "current_system_exact": int(exact35_mask.sum()),
        "ranknear_repair": int(ranknear31.sum()),
        "psd_repair": int(psd31.sum()),
    }
    print("counts", counts, flush=True)

    # True exclusive timings: consecutive events inside one complete route.
    for _ in range(2):
        owned31_profile(exact31, ranknear31, psd31)
    phase_samples = []
    for _ in range(9):
        clear_l2_cache()
        _, phases, _ = owned31_profile(exact31, ranknear31, psd31)
        phase_samples.append(phases)
    phase_medians = {
        name: statistics.median(sample[name] for sample in phase_samples)
        for name in phase_samples[0]
    }

    output31, _, snapshots = owned31_profile(
        exact31, ranknear31, psd31, snapshots=True
    )
    full_output = full_owned_exact35(
        exact35, local_clustered, local_ranknear, local_psd
    )
    full_check = check_implementation(exact35, full_output)
    output31_check = check_implementation(exact31, output31)

    raw_eigen, raw_orth = row_metrics(
        snapshots["tridiagonal"],
        snapshots["raw_vectors"],
        snapshots["raw_values"],
    )
    repaired_eigen, repaired_orth = row_metrics(
        snapshots["tridiagonal"],
        snapshots["leaf_repaired_vectors"],
        snapshots["leaf_repaired_values"],
    )
    pre_eigen, pre_orth = row_metrics(
        exact31,
        snapshots["pre_newton_vectors"],
        snapshots["leaf_repaired_values"],
    )
    final_eigen, final_orth = row_metrics(exact31, output31[0], output31[1])
    numerical = {
        "raw_leaf42": profile_rows(labels31, raw_eigen, raw_orth),
        "after_leaf_repairs": profile_rows(
            labels31, repaired_eigen, repaired_orth
        ),
        "after_replays_before_newton": profile_rows(
            labels31, pre_eigen, pre_orth
        ),
        "final": profile_rows(labels31, final_eigen, final_orth),
        "owned31_checker": output31_check,
        "full_exact35_checker": full_check,
    }

    # Whole-route budget anchors, all on the same current binary/input.
    full_owned_timing = timed(
        lambda: full_owned_exact35(
            exact35, local_clustered, local_ranknear, local_psd
        ),
        7,
    )
    current_system_exact_timing = timed(
        lambda: sub._xsyev_batched_inplace(exact35.clone()), 5
    )
    owned_parent_timing = timed(lambda: owned_parent(data), 5)
    owned_parent_output = owned_parent(data)
    owned_parent_check = check_implementation(data, owned_parent_output)
    production_parent_timing = timed(lambda: sub.custom_kernel(data), 5)
    production_parent_check = check_implementation(data, sub.custom_kernel(data))

    # Largest-stage candidate: cluster2 DSM ownership, not the old cluster4
    # warpgroups and not descriptor-TMA.  Factor input is fixed.
    fixed_band, _ = sub.dense_to_band32(
        exact31, precision="tf32x3", save_panels=False
    )
    reference_tri, reference_reflectors = reduce(fixed_band, 4, 1024)
    candidate_tri, candidate_reflectors = reduce(fixed_band, 2, 1024)
    torch.cuda.synchronize()
    reflector_column = torch.arange(1024, device=exact31.device)[:, None]
    reflector_block = torch.arange(32, device=exact31.device)[None, :]
    live_blocks = torch.clamp(1024 - reflector_column - 2, min=0)
    live_blocks = (live_blocks + 31) // 32
    live_reflector = reflector_block < live_blocks
    live_reflector_difference = (
        candidate_reflectors[..., :32]
        - reference_reflectors[..., :32]
    ).abs()
    candidate_numerical = {
        "tridiagonal_max_abs_difference": float(
            (candidate_tri - reference_tri).abs().amax()
        ),
        # Only lanes [0, 32) are live.  The 64-float storage pitch leaves its
        # upper half intentionally unwritten and therefore incomparable.
        "reflector_max_abs_difference": float(
            live_reflector_difference[:, live_reflector, :].amax()
        ),
        "finite": bool(
            torch.isfinite(candidate_tri).all()
            and torch.isfinite(candidate_reflectors).all()
        ),
    }
    chase_paired = paired(
        lambda: reduce(fixed_band, 4, 1024),
        lambda: reduce(fixed_band, 2, 1024),
        18,
    )
    projected_parent_ms = (
        owned_parent_timing["median_ms"] - chase_paired["saving_ms"]
    )
    projected_parent_improvement = (
        chase_paired["saving_ms"] / owned_parent_timing["median_ms"]
    )
    gate = (
        full_check[0]
        and owned_parent_check[0]
        and candidate_numerical["finite"]
        and candidate_numerical["tridiagonal_max_abs_difference"] == 0.0
        and candidate_numerical["reflector_max_abs_difference"] == 0.0
        and projected_parent_improvement >= 0.03
    )

    result = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "seed": {"declared": SEED, "actual": seed},
        "counts": counts,
        "historical_context": {
            "e444_owned_exact_ms": 62.5829,
            "e444_owned_parent_ms": 87.9986,
            "e455_chain_only_ms": 14.1650,
            "e455_complete_chase_ms": 28.0249,
        },
        "exclusive_phase_medians_ms": phase_medians,
        "exclusive_phase_samples_ms": phase_samples,
        "numerical_failure_audit": numerical,
        "complete_full_owned_exact35": full_owned_timing,
        "current_system_exact35": current_system_exact_timing,
        "complete_owned_parent": {
            **owned_parent_timing,
            "checker": owned_parent_check,
        },
        "current_production_parent": {
            **production_parent_timing,
            "checker": production_parent_check,
        },
        "parent_budget_ms": PARENT_BUDGET_MS,
        "owned_parent_gap_to_budget_ms": (
            owned_parent_timing["median_ms"] - PARENT_BUDGET_MS
        ),
        "largest_stage": max(
            (
                (value, name)
                for name, value in phase_medians.items()
                if name != "complete_owned31"
            )
        )[1],
        "bounded_candidate": {
            "description": (
                "cluster2 DSM ownership for B32 chase versus cluster4; "
                "no descriptor-TMA and no old cluster4 warpgroups"
            ),
            "numerical": candidate_numerical,
            "paired_stage": chase_paired,
            "projected_owned_parent_ms": projected_parent_ms,
            "projected_owned_parent_improvement_fraction": (
                projected_parent_improvement
            ),
            "projected_gap_to_49ms_ms": projected_parent_ms - PARENT_BUDGET_MS,
        },
        "submission_modified": False,
    }
    if gate:
        # This path is intentionally only reached if the fixed-stage result is
        # byte-identical and the end-to-end extrapolation clears three percent.
        candidate_output = full_owned_exact35(
            exact35,
            local_clustered,
            local_ranknear,
            local_psd,
            cluster=2,
        )
        result["bounded_candidate"]["complete_checker"] = check_implementation(
            exact35, candidate_output
        )
        result["bounded_candidate"]["complete_timing"] = timed(
            lambda: full_owned_exact35(
                exact35,
                local_clustered,
                local_ranknear,
                local_psd,
                cluster=2,
            ),
            7,
        )
        result["decision"] = "continue: stage and projected parent gates passed"
    else:
        result["decision"] = (
            "close: correct owned route cannot reach 3% projected parent gain "
            "with bounded cluster2 chase candidate"
        )

    print("phases", phase_medians, flush=True)
    print("numerical", numerical, flush=True)
    print("full_owned_exact35", full_owned_timing, full_check, flush=True)
    print("owned_parent", owned_parent_timing, owned_parent_check, flush=True)
    print(
        "production_parent",
        production_parent_timing,
        production_parent_check,
        flush=True,
    )
    print("candidate", result["bounded_candidate"], flush=True)
    print("decision", result["decision"], flush=True)
    path = ROOT / "results" / "band32_b200_exact35_budget.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
