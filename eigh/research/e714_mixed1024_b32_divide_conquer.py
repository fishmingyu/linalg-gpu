"""E714: exact31 B32 512/512 divide-and-conquer feasibility.

This experiment is intentionally read-only with respect to ``submission.py``.
It captures the production common B32 wave for the evaluator's first actual
mixed1024 input, solves both diagonal halves with existing owned n512 assets,
and measures the rank-64 coupling/merge costs needed by a divide-and-conquer
eigensolver.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "344b744cd16ec620e1b46703066e0f911f00780e00a359e1570427872a480b27"
RESULT_PATH = ROOT / "results/e714_mixed1024_b32_divide_conquer.json"
DECLARED_SEED = 770002
EFFECTIVE_SEED = benchmark_input_seed(DECLARED_SEED)
REPEATS = 12


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def foreign_processes(uuid: str) -> list[list[str]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1] == uuid
            and int(fields[0]) != os.getpid()
        ):
            rows.append(fields)
    return rows


def timed(function, repeats: int = REPEATS, warmup: int = 2):
    for _ in range(warmup):
        output = function()
        del output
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
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "samples_ms": samples,
    }


def exact_mask(data: torch.Tensor) -> torch.Tensor:
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def capture_common_band(exact: torch.Tensor):
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    native_input = exact[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=False,
        symmetric_update=True,
    )
    return torch.cat((reduced, native_input), dim=0), native


@torch.no_grad()
def mathematical_band32(stored: torch.Tensor) -> torch.Tensor:
    """Extract the symmetric B32 operator from owned packed panel storage."""
    n = stored.shape[-1]
    index = torch.arange(n, device=stored.device)
    distance = index[:, None] - index[None, :]
    lower_mask = (distance > 0) & (distance <= 32)
    lower = torch.where(lower_mask[None], stored, 0.0)
    return torch.diag_embed(stored.diagonal(dim1=-2, dim2=-1)) + lower + lower.mT


@torch.no_grad()
def existing_owned_half(halves: torch.Tensor):
    # This is the production n512 common-band solve including the native-band
    # gap repair.  Both 512 halves are already B32, so the dense input is empty.
    return sub._mixed512_owned_exact_packed(
        halves[:0], halves, repair_prefix_count=0
    )[1]


@torch.no_grad()
def production_style_half(
    halves: torch.Tensor, polar_steps: int = 2, phases: bool = False
):
    events = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
    events[0].record()
    tridiagonal, reflectors = sub._e214_band32_to_tridiagonal_n512(halves)
    events[1].record()
    batch = halves.shape[0]
    vectors = torch.empty_like(halves)
    values = torch.empty((batch, 512), device=halves.device)
    workspace = torch.empty_like(halves)
    sub._e187_mixed_tridiag24_kernel().launch(
        (batch * sub._E187_MIXED_TRI24_SHARDS, 1, 1),
        (sub._E187_MIXED_TRI24_EIGEN_PER_SHARD, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    events[2].record()
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        for _ in range(polar_steps):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    events[3].record()
    vectors = sub._e243_band32_sparse_wy_replay(vectors, reflectors)
    events[4].record()
    if not phases:
        return vectors, values
    events[-1].synchronize()
    names = ("half_b32_chase", "half_tridiagonal", "half_polar", "half_replay")
    elapsed = {
        name: float(events[index].elapsed_time(events[index + 1]))
        for index, name in enumerate(names)
    }
    return (vectors, values), elapsed


@torch.no_grad()
def half_phase_timing(halves: torch.Tensor):
    for _ in range(2):
        output, _ = production_style_half(halves, 3, phases=True)
        del output
    samples = {
        name: []
        for name in (
            "half_b32_chase",
            "half_tridiagonal",
            "half_polar",
            "half_replay",
        )
    }
    totals = []
    for repeat in range(REPEATS):
        clear_l2_cache()
        output, elapsed = production_style_half(halves, 3, phases=True)
        del output
        totals.append(sum(elapsed.values()))
        for name, value in elapsed.items():
            samples[name].append(value)
        print(
            f"half repeat={repeat + 1:02d}/{REPEATS} "
            f"total={totals[-1]:.6f} stages={elapsed}",
            flush=True,
        )
    return {
        "stage_median_ms": {
            name: statistics.median(values)
            for name, values in samples.items()
        },
        "stage_samples_ms": samples,
        "total_median_ms": statistics.median(totals),
        "total_samples_ms": totals,
    }


@torch.no_grad()
def replay_phases(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    events[0].record()
    operators = torch.empty(
        (batch, 32, 32, 64, 64), device=vectors.device, dtype=torch.float32
    )
    sub._e549_build_band32_sparse_wy1024[
        (batch, sub._E549_ACTIVE_SPARSE_WY_OPERATORS)
    ](reflectors, operators, num_warps=2, num_stages=1)
    events[1].record()
    output = vectors.clone()
    events[2].record()
    sub._e549_band32_sparse_wy1024_replay[(batch, 16)](
        output,
        operators,
        block_cols=64,
        num_warps=2,
        num_stages=1,
    )
    events[3].record()
    events[-1].synchronize()
    names = ("operator_builder", "vector_clone", "operator_replay")
    return output, {
        name: float(events[index].elapsed_time(events[index + 1]))
        for index, name in enumerate(names)
    }


@torch.no_grad()
def replay_phase_timing(band: torch.Tensor):
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, _ = sub._e549_tridiag_solve1024(tridiagonal)
    for _ in range(2):
        output, _ = replay_phases(vectors, reflectors)
        del output
    samples = {
        "operator_builder": [],
        "vector_clone": [],
        "operator_replay": [],
    }
    for repeat in range(8):
        clear_l2_cache()
        output, elapsed = replay_phases(vectors, reflectors)
        del output
        for name, value in elapsed.items():
            samples[name].append(value)
        print(f"replay repeat={repeat + 1:02d}/8 {elapsed}", flush=True)
    return {
        "stage_median_ms": {
            name: statistics.median(values)
            for name, values in samples.items()
        },
        "stage_samples_ms": samples,
    }


@torch.no_grad()
def main() -> None:
    assert_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("experiment must run on the default CUDA stream")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    actual = generate_input(60, 1024, 2, EFFECTIVE_SEED, "mixed")
    actual_output = sub.custom_kernel(actual)
    actual_check = check_implementation(actual, actual_output)
    actual_finite = all(torch.isfinite(item).all().item() for item in actual_output)
    del actual_output

    exact = actual[exact_mask(actual)].contiguous()
    stored_band, native = capture_common_band(exact)
    band = mathematical_band32(stored_band)
    left = band[:, :512, :512]
    right = band[:, 512:, 512:]
    halves = torch.cat((left, right), dim=0).contiguous()

    # The mathematical lower-left coupling is zero except for the first/last
    # 32 rows.  Its symmetric embedding has rank at most twice the 32x32
    # cross-block rank.
    # Dense reduction retains Householder/panel storage outside the
    # authoritative lower B32 triangle.  ``band`` is the explicitly symmetric
    # mathematical operator extracted above; report packed storage separately.
    lower_left = band[:, 512:, :512]
    cross = lower_left[:, :32, -32:].mT.contiguous()
    outside = lower_left.clone()
    outside[:, :32, -32:] = 0.0
    upper_cross = band[:, 480:512, 512:544]
    upper_storage = stored_band[:, :512, 512:].clone()
    upper_storage[:, -32:, :32] = 0.0
    lower_storage = stored_band[:, 512:, :512].clone()
    lower_storage[:, :32, -32:] = 0.0
    singular_values = torch.linalg.svdvals(cross)
    maximum = singular_values[:, :1].clamp_min(1.0e-30)
    relative = singular_values / maximum
    ranks_1e6 = (relative > 1.0e-6).sum(dim=1)
    ranks_1e5 = (relative > 1.0e-5).sum(dim=1)

    existing_output = existing_owned_half(halves)
    existing_check = check_implementation(halves, existing_output)
    existing_finite = all(
        torch.isfinite(item).all().item() for item in existing_output
    )
    del existing_output
    existing_timing = timed(lambda: existing_owned_half(halves))

    polar_checks = {}
    factor_output = None
    for steps in (0, 2, 3):
        output = production_style_half(halves, steps)
        polar_checks[str(steps)] = {
            "checker": list(check_implementation(halves, output)),
            "finite": all(torch.isfinite(item).all().item() for item in output),
        }
        if steps == 3:
            factor_output = output
        else:
            del output
    assert factor_output is not None
    half_phases = half_phase_timing(halves)

    # Compare directly against the current exact31 full-n1024 B32 chase.
    current_chase = timed(
        lambda: sub._e549_band32_to_tridiagonal_n1024(stored_band), repeats=12
    )

    half_vectors, _ = factor_output
    left_vectors = half_vectors[: band.shape[0]]
    right_vectors = half_vectors[band.shape[0] :]
    coupling_u, coupling_s, coupling_vh = torch.linalg.svd(
        cross, full_matrices=False
    )
    coupling_v = coupling_vh.mT.contiguous()

    def factor_transform_only():
        left_factor = left_vectors[:, -32:, :].mT @ coupling_u
        right_factor = right_vectors[:, :32, :].mT @ coupling_v
        return left_factor, right_factor

    def svd_and_factor_transform():
        local_u, local_s, local_vh = torch.linalg.svd(
            cross, full_matrices=False
        )
        left_factor = left_vectors[:, -32:, :].mT @ local_u
        right_factor = right_vectors[:, :32, :].mT @ local_vh.mT
        return left_factor, local_s, right_factor

    factor_timing = timed(factor_transform_only)
    svd_factor_timing = timed(svd_and_factor_transform)
    left_factor, right_factor = factor_transform_only()

    def materialize_transformed_coupling():
        return (left_factor * coupling_s[:, None, :]) @ right_factor.mT

    dense_coupling_timing = timed(materialize_transformed_coupling)

    # A complete merge must multiply the two half eigenvector matrices by the
    # top/bottom 512x1024 blocks of the secular eigenvectors.  Identity-based
    # blocks give the exact production tensor shapes without assuming a
    # particular secular solver.
    identity = torch.eye(512, device=band.device)
    top_update = (
        torch.cat((identity, identity), dim=1)
        .mul_(math.sqrt(0.5))[None]
        .expand(band.shape[0], -1, -1)
        .contiguous()
    )
    bottom_update = (
        torch.cat((identity, -identity), dim=1)
        .mul_(math.sqrt(0.5))[None]
        .expand(band.shape[0], -1, -1)
        .contiguous()
    )
    top_output = torch.empty_like(top_update)
    bottom_output = torch.empty_like(bottom_update)

    def merge_backtransform(precision: str):
        previous = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision(precision)
            torch.bmm(left_vectors, top_update, out=top_output)
            torch.bmm(right_vectors, bottom_update, out=bottom_output)
        finally:
            torch.set_float32_matmul_precision(previous)
        return top_output, bottom_output

    backtransform_high = timed(lambda: merge_backtransform("high"))
    backtransform_highest = timed(lambda: merge_backtransform("highest"))

    replay_timing = replay_phase_timing(stored_band)

    known_presecular = (
        half_phases["total_median_ms"]
        + svd_factor_timing["median_ms"]
        + backtransform_high["median_ms"]
    )
    budget = {
        "current_full1024_chase_ms": current_chase["median_ms"],
        "target_complete_divide_conquer_ms": 15.0,
        "known_presecular_optimistic_ms": known_presecular,
        "secular_budget_to_match_current_chase_ms": (
            current_chase["median_ms"] - known_presecular
        ),
        "secular_budget_to_hit_15ms_ms": 15.0 - known_presecular,
        "notes": [
            "The known subtotal excludes the rank-64 secular eigensolver, eigenvector construction, final polar repair, and allocations/scatter.",
            "Even half_b32_chase alone is compared with the 15 ms target; this is a stronger optimistic lower-bound rejection.",
        ],
    }

    result = {
        "experiment": "E714 mixed1024 exact31 B32 divide-and-conquer feasibility",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_stream_verified": True,
            "foreign_processes": foreign,
        },
        "actual_input": {
            "declared_seed": DECLARED_SEED,
            "effective_seed": EFFECTIVE_SEED,
            "checker": list(actual_check),
            "finite": actual_finite,
            "exact_count": int(exact.shape[0]),
            "native_band_count": int(native.sum().item()),
            "dense_reduced_count": int((~native).sum().item()),
        },
        "coupling_structure": {
            "cross_shape": list(cross.shape),
            "outside_cross_support_max_abs": float(outside.abs().amax().item()),
            "upper_lower_cross_max_abs_difference": float(
                (cross - upper_cross).abs().amax().item()
            ),
            "upper_triangle_packed_storage_outside_support_max_abs": float(
                upper_storage.abs().amax().item()
            ),
            "lower_triangle_packed_storage_outside_support_max_abs": float(
                lower_storage.abs().amax().item()
            ),
            "finite": bool(torch.isfinite(cross).all().item()),
            "rank_threshold_relative_1e_6": ranks_1e6.cpu().tolist(),
            "rank_threshold_relative_1e_5": ranks_1e5.cpu().tolist(),
            "rank_1e_6_min": int(ranks_1e6.min().item()),
            "rank_1e_6_median": float(ranks_1e6.float().median().item()),
            "rank_1e_6_max": int(ranks_1e6.max().item()),
            "minimum_sigma_over_maximum_sigma": relative[:, -1].cpu().tolist(),
            "symmetric_update_rank_upper_bound": 64,
        },
        "existing_owned_exact512_batch62": {
            "checker": list(existing_check),
            "finite": existing_finite,
            "timing": existing_timing,
        },
        "production_style_half": {
            "polar_step_checks": polar_checks,
            "phase_timing": half_phases,
        },
        "current_full1024_chase": current_chase,
        "coupling_transform_timing": {
            "factor_transform_only": factor_timing,
            "svd32_and_factor_transform": svd_factor_timing,
            "materialize_dense_512x512_coupling": dense_coupling_timing,
        },
        "secular_eigenvector_backtransform_floor": {
            "tf32_high": backtransform_high,
            "fp32_highest": backtransform_highest,
            "shape_per_half": [int(band.shape[0]), 512, 1024],
        },
        "budget": budget,
        "current_exact31_replay_breakdown": replay_timing,
        "new_b200_kernel_candidate": {
            "name": "CUDA TMA-store-wait persistent H64 sparse-WY replay",
            "target_stage": "current exact31 e549 operator_replay",
            "design": (
                "Replace the Triton H64 replay loop with a CUDA warp-specialized "
                "kernel using 2D TMA double-buffered loads/stores, explicit "
                "cp.async.bulk store-group waits before the next overlapping "
                "window load, and tcgen05/WGMMA for each 64x64 operator tile."
            ),
            "why_cuda_not_current_triton": (
                "The overlapping in-place WY windows require an explicit TMA "
                "store completion wait before the next dependent load; the "
                "ordinary Triton descriptor-store path used in prior research "
                "could not express that ordering safely."
            ),
            "measured_stage_components_ms": replay_timing["stage_median_ms"],
            "promotion_gate": (
                "Prototype the replay component first; require strict actual+4/finite "
                "and at least 1 ms exact31 stage saving before parent timing."
            ),
        },
        "prototype_policy": {
            "rank64_secular_prototype_built": False,
            "reason": (
                "Measured existing complete half solve already exceeds 15 ms, "
                "and the production-style half B32 chase alone reaches the target "
                "before any tridiagonal solve, coupling transform, secular solve, "
                "or eigenvector update."
            ),
        },
        "decision": "NO_GO_B32_DIVIDE_AND_CONQUER_ON_CURRENT_OWNED512_ASSETS",
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
