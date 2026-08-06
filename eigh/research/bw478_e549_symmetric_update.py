"""Route-local symmetric-tile dense-to-B32 update for E549 exact rows."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import reference as ref
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


EXPECTED_HASH = "6f335076cca9df1cd9c39d89b7b469a963cd61e077ad707a15c2317b5291fec8"
RESULT_PATH = ROOT / "results/bw478_e549_symmetric_update.json"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
ORIGINAL_BLOCK_UPDATE = sub._compact_block_update
ORIGINAL_OWNED = sub._e549_owned_exact1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


@functools.cache
def triangular_pairs(device_index: int, tiles: int):
    rows = []
    columns = []
    for row in range(tiles):
        for column in range(row, tiles):
            rows.append(row)
            columns.append(column)
    device = torch.device("cuda", device_index)
    return (
        torch.tensor(rows, device=device, dtype=torch.int32),
        torch.tensor(columns, device=device, dtype=torch.int32),
    )


@triton.jit
def symmetric_update_upper_kernel(
    matrix,
    panel,
    companion,
    output,
    pair_rows,
    pair_columns,
    n: tl.constexpr,
    active_start,
    panel_rows,
    block: tl.constexpr,
    use_tf32x3: tl.constexpr,
):
    batch = tl.program_id(0)
    pair = tl.program_id(1)
    tile_m = tl.load(pair_rows + pair)
    tile_n = tl.load(pair_columns + pair)
    rows = tile_m * block + tl.arange(0, block)
    cols = tile_n * block + tl.arange(0, block)
    rank = tl.arange(0, 32)
    row_mask = rows < n
    col_mask = cols < n
    a = tl.load(
        matrix + batch * n * n + rows[:, None] * n + cols[None, :],
        mask=row_mask[:, None] & col_mask[None, :],
        other=0.0,
    )
    local_rows = rows - active_start
    local_cols = cols - active_start
    vr = tl.load(
        panel + batch * panel_rows * 32
        + local_rows[:, None] + rank[None, :] * panel_rows,
        mask=(local_rows[:, None] >= 0) & (local_rows[:, None] < panel_rows),
        other=0.0,
    )
    vc = tl.load(
        panel + batch * panel_rows * 32
        + local_cols[:, None] + rank[None, :] * panel_rows,
        mask=(local_cols[:, None] >= 0) & (local_cols[:, None] < panel_rows),
        other=0.0,
    )
    wr = tl.load(
        companion + batch * n * 32 + rows[:, None] * 32 + rank[None, :],
        mask=row_mask[:, None],
        other=0.0,
    )
    wc = tl.load(
        companion + batch * n * 32 + cols[:, None] * 32 + rank[None, :],
        mask=col_mask[:, None],
        other=0.0,
    )
    if use_tf32x3:
        update = tl.dot(vr, tl.trans(wc), input_precision="tf32x3")
        update += tl.dot(wr, tl.trans(vc), input_precision="tf32x3")
    else:
        update = tl.dot(vr, tl.trans(wc), input_precision="tf32")
        update += tl.dot(wr, tl.trans(vc), input_precision="tf32")
    result = a - update
    tl.store(
        output + batch * n * n + rows[:, None] * n + cols[None, :],
        result,
        mask=row_mask[:, None] & col_mask[None, :],
    )
    off_diagonal = tile_m != tile_n
    tl.store(
        output + batch * n * n + cols[:, None] * n + rows[None, :],
        tl.trans(result),
        mask=(
            off_diagonal
            & col_mask[:, None]
            & row_mask[None, :]
        ),
    )


def candidate_block_update(
    matrix: torch.Tensor,
    panel: torch.Tensor,
    triangular: torch.Tensor,
    *,
    active_start: int,
    precision: str,
):
    batch = matrix.shape[0]
    n = matrix.shape[-1]
    panel_rows = n - active_start
    tiles = triton.cdiv(n, 64)
    product = torch.empty((batch, n, 32), device=matrix.device)
    sub._compact_matrix_panel_kernel[(batch, tiles)](
        matrix,
        panel,
        product,
        n,
        active_start,
        panel_rows,
        block_m=64,
        block_k=64,
        use_tf32x3=precision == "tf32x3",
        num_warps=8,
        num_stages=3,
    )
    companion = torch.empty_like(product)
    sub._compact_companion_kernel[(batch, tiles)](
        product,
        panel,
        triangular,
        companion,
        n,
        active_start,
        panel_rows,
        block_m=64,
        block_k=64,
        num_warps=8,
        num_stages=2,
    )
    output = torch.empty_like(matrix)
    pair_rows, pair_columns = triangular_pairs(matrix.device.index, tiles)
    symmetric_update_upper_kernel[(batch, pair_rows.numel())](
        matrix,
        panel,
        companion,
        output,
        pair_rows,
        pair_columns,
        n,
        active_start,
        panel_rows,
        block=64,
        use_tf32x3=precision == "tf32x3",
        num_warps=8,
        num_stages=2,
    )
    return output


@contextlib.contextmanager
def patched_block(enabled):
    sub._compact_block_update = (
        candidate_block_update if enabled else ORIGINAL_BLOCK_UPDATE
    )
    try:
        yield
    finally:
        sub._compact_block_update = ORIGINAL_BLOCK_UPDATE


@torch.no_grad()
def candidate_owned(matrix):
    with patched_block(True):
        return ORIGINAL_OWNED(matrix)


@contextlib.contextmanager
def patched_owned(enabled):
    sub._e549_owned_exact1024 = candidate_owned if enabled else ORIGINAL_OWNED
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_OWNED


@torch.no_grad()
def parent(data, candidate):
    with patched_owned(candidate):
        return sub.custom_kernel(data)


def matrix_for(declared):
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def exact_mask(data):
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
def dense_exact(data):
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    return exact[~native].contiguous(), exact, native


def timed_once(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def strict_pairs(production, candidate, pairs, label):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    production_samples = []
    candidate_samples = []
    savings = []
    orders = []
    for index in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        orders.append(",".join(name for name, _ in order))
        for name, function in order:
            local[name] = timed_once(function)
        production_samples.append(local["production"])
        candidate_samples.append(local["candidate"])
        savings.append(local["production"] - local["candidate"])
        print(
            f"{label} pair={index + 1:02d}/{pairs} "
            f"prod={local['production']:.6f} cand={local['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    production_median = statistics.median(production_samples)
    candidate_median = statistics.median(candidate_samples)
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "orders": orders,
        "production_samples_ms": production_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_savings_ms": savings,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "paired_saving_median_ms": paired_saving,
        "paired_reduction_fraction": paired_saving / production_median,
        "independent_reduction_fraction": 1.0 - candidate_median / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def stage_call(matrix, candidate):
    with patched_block(candidate):
        return sub.dense_to_band32(
            matrix, precision="tf32", save_panels=True
        )


@torch.no_grad()
def parent_checks(data):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
        "max_abs_q_difference": float(
            (production[0] - candidate[0]).abs().amax().item()
        ),
        "max_abs_l_difference": float(
            (production[1] - candidate[1]).abs().amax().item()
        ),
    }
    del production, candidate
    return result


def foreign_processes(uuid):
    completed = subprocess.run(
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory "
        "--format=csv,noheader,nounits",
        shell=True,
        check=True,
        text=True,
        capture_output=True,
    )
    return [
        line
        for line in completed.stdout.splitlines()
        if uuid in line and int(line.split(",", 1)[0]) != os.getpid()
    ]


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("not on default CUDA queue")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"GPU not exclusive: {foreign}")

    actual = matrix_for(DECLARED_SEED)
    dense, exact, native = dense_exact(actual)
    labels = mixed_labels(60, 1024, benchmark_input_seed(DECLARED_SEED))
    exact_labels = labels[exact_mask(actual)]
    remaining_labels = exact_labels[~native]
    profile_counts = {
        profile: int((remaining_labels == index).sum().item())
        for index, profile in enumerate(ref._MIXED_PROFILES)
        if bool((remaining_labels == index).any())
    }

    production_stage = stage_call(dense, False)
    candidate_stage = stage_call(dense, True)
    torch.cuda.synchronize()
    stage_difference = {
        "band_max_abs": float(
            (production_stage[0] - candidate_stage[0]).abs().amax().item()
        ),
        "band_production_asymmetry_max_abs": float(
            (production_stage[0] - production_stage[0].mT).abs().amax().item()
        ),
        "band_candidate_asymmetry_max_abs": float(
            (candidate_stage[0] - candidate_stage[0].mT).abs().amax().item()
        ),
        "panel_count_production": len(production_stage[1]),
        "panel_count_candidate": len(candidate_stage[1]),
        "panel_max_abs": max(
            float((left[1] - right[1]).abs().amax().item())
            for left, right in zip(production_stage[1], candidate_stage[1])
        ),
        "triangular_max_abs": max(
            float((left[2] - right[2]).abs().amax().item())
            for left, right in zip(production_stage[1], candidate_stage[1])
        ),
    }
    del production_stage, candidate_stage
    stage_timing = strict_pairs(
        lambda: stage_call(dense, False),
        lambda: stage_call(dense, True),
        STAGE_PAIRS,
        "stage",
    )
    stage_gate = bool(
        stage_timing["paired_reduction_fraction"] >= 0.10
        or stage_timing["paired_saving_median_ms"] >= 0.8
    )
    actual_checks = parent_checks(actual)
    actual_pass = bool(actual_checks["production"][0] and actual_checks["candidate"][0])

    result = {
        "experiment": "BW478_e549_symmetric_update",
        "submission_sha256_before": EXPECTED_HASH,
        "device": {
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_queue_verified": True,
        },
        "foreign_gpu_processes_before": foreign,
        "actual_counts": {
            "exact": int(exact.shape[0]),
            "native_band": int(native.sum().item()),
            "dense_to_b32": int(dense.shape[0]),
            "remaining_profile_counts": profile_counts,
        },
        "prior_art_audit": {
            "e537": "TF32 one-product dense update is already the accepted precision point",
            "e471": "B16 reduction regressed versus B32",
            "e448": "direct structured spectral solvers failed spectrum/PSD/rank/nearrank residuals",
            "current_backtransform": "already uses fused shrinking compact-WY panels",
            "untried_opportunity": "current symmetric update launches all 256 tile pairs despite exact symmetry",
        },
        "candidate": {
            "scope": "E549 dense-to-B32 _compact_block_update only",
            "tile_grid": "256 full tiles -> 136 upper-triangular tiles with mirrored store",
            "unchanged": "QR panel, T factor, product, companion, saved panels, common wave, and backtransform",
        },
        "stage_difference": stage_difference,
        "stage_timing": stage_timing,
        "stage_gate_ge_10pct_or_0p8ms": stage_gate,
        "actual_checks": actual_checks,
        "parent_timing": None,
        "rotations": [],
        "gate": None,
        "decision": "RUNNING",
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    assert_hash("after_stage")
    if not (stage_gate and actual_pass):
        result["decision"] = "REJECT_STAGE_OR_ACTUAL_CORRECTNESS"
        result["submission_sha256_after"] = source_hash()
        result["submission_modified"] = False
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return

    result["parent_timing"] = strict_pairs(
        lambda: parent(actual, False),
        lambda: parent(actual, True),
        PARENT_PAIRS,
        "parent",
    )
    for global_seed in ROTATIONS:
        declared = _combine(DECLARED_SEED, global_seed)
        data = matrix_for(declared)
        checks = parent_checks(data)
        result["rotations"].append(
            {
                "global_seed": global_seed,
                "declared_seed": declared,
                "effective_seed": benchmark_input_seed(declared),
                "checks": checks,
            }
        )
        print(f"rotation={global_seed} checks={checks}", flush=True)
        del data
        assert_hash(f"rotation_{global_seed}")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    all_checks = bool(
        actual_pass
        and len(result["rotations"]) == 4
        and all(
            row["checks"]["production"][0]
            and row["checks"]["candidate"][0]
            for row in result["rotations"]
        )
    )
    parent_gate = result["parent_timing"]["paired_reduction_fraction"] >= 0.005
    promote = stage_gate and parent_gate and all_checks
    result["gate"] = {
        "stage_ge_10pct_or_0p8ms": stage_gate,
        "parent_ge_half_percent_32pairs": parent_gate,
        "actual_and_four_rotations": all_checks,
        "passed": promote,
    }
    result["decision"] = (
        "PROMOTE_E549_ROUTE_LOCAL_SYMMETRIC_UPDATE"
        if promote
        else "REJECT_PARENT_OR_ROTATION_GATE"
    )
    if promote:
        result["minimal_current_hash_patch_plan"] = {
            "required_submission_sha256": EXPECTED_HASH,
            "current_block_update_line": inspect.getsourcelines(sub._compact_block_update)[1],
            "current_owned_exact_line": inspect.getsourcelines(sub._e549_owned_exact1024)[1],
            "scope": "route-local E549 dense exact rows only",
            "changes": [
                "add cached 16x16 upper-triangular tile index tensors (136 pairs)",
                "add the symmetric update kernel that computes each upper tile once and mirrors its transpose",
                "add an E549-local block-update/dense-to-B32 mode using that kernel",
                "select the mode only at both dense_to_band32 call sites inside _e549_owned_exact1024",
            ],
            "unchanged": [
                "all non-E549 dense_to_band32 callers",
                "native-band detection and common-wave ordering",
                "QR panel kernels, T factors, product and companion kernels",
                "steps42, two polar iterations, operator replay, dense backtransform",
                "default queue; no additional stream/event",
            ],
        }
    assert_hash("finish")
    result["submission_sha256_after"] = source_hash()
    result["submission_modified"] = False
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "stage_difference": stage_difference,
                "stage_timing": stage_timing,
                "actual_checks": actual_checks,
                "parent_timing": result["parent_timing"],
                "gate": result["gate"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
