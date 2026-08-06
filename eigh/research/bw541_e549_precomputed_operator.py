"""Precompute the fixed 64x64 compact-WY replay operators for E549.

The current Triton replay performs three serial matrix products for every
window/spatial block and every independent output-column tile.  This
research-only candidate forms H = I - V T^T V^T once per reflector block,
then reuses H across all 32 output-column tiles.  The hot dependency chain is
therefore one dot instead of three; this is not a mechanical language port.
"""

from __future__ import annotations

from contextlib import contextmanager
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASH = "f848cb077ce3d387fbc38e733e722272a95bc8cadb3573d6d568a32a3afa7867"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_REPLAY = sub._e549_sparse_wy1024_replay


@triton.jit
def build_operators(reflectors, operators):
    batch = tl.program_id(0)
    window_id = tl.program_id(1)
    spatial_block = tl.program_id(2)
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 1021 - window_id * 32
    column = high_column - rank
    block_count = (1024 - column - 2 + 31) // 32
    active = (column >= 0) & (spatial_block < block_count)
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    reflector_mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 1024)
    )
    address = (
        reflectors
        + batch * 1024 * 32 * 64
        + (column[None, :] * 32 + spatial_block) * 64
        + reflector_lane
    )
    vectors = tl.load(address, mask=reflector_mask, other=0.0)
    gram = tl.dot(tl.trans(vectors), vectors, input_precision="ieee")
    row = rank[:, None]
    col = rank[None, :]
    triangular = tl.where(
        (row == col) & active[:, None], 2.0, 0.0
    ).to(tl.float32)
    for current_column in tl.static_range(1, 32):
        gram_column = tl.sum(
            tl.where(col == current_column, gram, 0.0), axis=1
        )
        overlap = tl.sum(
            tl.where(
                col < current_column,
                triangular * gram_column[None, :],
                0.0,
            ),
            axis=1,
        )
        triangular = tl.where(
            (col == current_column) & (row < current_column),
            (-2.0 * overlap)[:, None],
            triangular,
        )

    # Amortize the two right-hand compact-WY products over all 32 independent
    # output-column tiles.  Replay now has one dependency dot per block.
    weighted = tl.dot(
        vectors, tl.trans(triangular), input_precision="tf32x3"
    )
    product = tl.dot(
        weighted, tl.trans(vectors), input_precision="tf32x3"
    )
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    operator = tl.where(
        operator_row == operator_col, 1.0, 0.0
    ) - product
    base = (
        (batch * 32 + window_id) * 32 + spatial_block
    ) * 64 * 64
    tl.store(
        operators + base + operator_row * 64 + operator_col,
        operator,
    )


@triton.jit
def replay_operators(q, operators, block_cols: tl.constexpr):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    columns = column_tile * block_cols + tl.arange(0, block_cols)
    column_mask = columns < 1024
    q_base = batch * 1024 * 1024
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]

    for window_id in tl.range(0, 32):
        high_column = 1021 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (1024 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            base = (
                (batch * 32 + window_id) * 32 + spatial_block
            ) * 64 * 64
            operator = tl.load(
                operators + base + operator_row * 64 + operator_col
            )
            rows = union_start + local_row
            row_mask = (rows >= 0) & (rows < 1024)
            tile = tl.load(
                q + q_base + rows[:, None] * 1024 + columns[None, :],
                mask=row_mask[:, None] & column_mask[None, :],
                other=0.0,
            )
            tile = tl.dot(operator, tile, input_precision="tf32x3")
            tl.store(
                q + q_base + rows[:, None] * 1024 + columns[None, :],
                tile,
                mask=row_mask[:, None] & column_mask[None, :],
            )


@torch.no_grad()
def candidate_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64),
        device=vectors.device,
        dtype=torch.float32,
    )
    build_operators[(batch, 32, 32)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    replay_operators[(batch, 32)](
        output,
        operators,
        block_cols=32,
        num_warps=2,
        num_stages=1,
    )
    return output


def submission_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(declared_seed: int) -> torch.Tensor:
    return generate_input(
        60,
        1024,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


def exact_mask(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered), {
        "dense": int(dense.sum().item()),
        "repeated": int(repeated.sum().item()),
        "clustered": int(clustered.sum().item()),
        "exact": int((~(dense | repeated | clustered)).sum().item()),
    }


@contextmanager
def patched():
    sub._e549_sparse_wy1024_replay = candidate_replay
    try:
        yield
    finally:
        sub._e549_sparse_wy1024_replay = ORIGINAL_REPLAY


def parent(data, candidate: bool):
    if not candidate:
        return sub.custom_kernel(data)
    with patched():
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_replay(data):
    captured = {}

    def wrapper(vectors, reflectors):
        captured["vectors"] = vectors.detach().clone()
        captured["reflectors"] = reflectors.detach().clone()
        return ORIGINAL_REPLAY(vectors, reflectors)

    sub._e549_sparse_wy1024_replay = wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._e549_sparse_wy1024_replay = ORIGINAL_REPLAY
    torch.cuda.synchronize()
    checked = check_implementation(data, output)
    del output
    if "vectors" not in captured:
        raise RuntimeError("actual mixed1024 did not reach E549 replay")
    return captured["vectors"], captured["reflectors"], checked


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = begin.elapsed_time(end)
    del output
    return value


def strict_pairs(production, candidate, pairs: int):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "median_paired_saving_ms": paired_saving,
        "paired_improvement_fraction": paired_saving / production_median,
        "independent_improvement_fraction": (
            1.0 - candidate_median / production_median
        ),
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def profile_current(vectors, reflectors, repeats: int):
    rows = []
    for _ in range(2):
        ORIGINAL_REPLAY(vectors, reflectors)
    torch.cuda.synchronize()
    for _ in range(repeats):
        clear_l2_cache()
        start = torch.cuda.Event(True)
        factor_end = torch.cuda.Event(True)
        clone_end = torch.cuda.Event(True)
        replay_end = torch.cuda.Event(True)
        start.record()
        batch = vectors.shape[0]
        factors = torch.empty(
            (batch, 32, 32, 32, 32),
            device=vectors.device,
            dtype=torch.float32,
        )
        sub._e549_build_band32_sparse_wy1024[(batch, 32, 32)](
            reflectors, factors, num_warps=2, num_stages=1
        )
        factor_end.record()
        output = vectors.clone()
        clone_end.record()
        sub._e549_band32_sparse_wy1024_replay[(batch, 32)](
            output,
            reflectors,
            factors,
            block_cols=32,
            num_warps=2,
            num_stages=1,
        )
        replay_end.record()
        replay_end.synchronize()
        rows.append(
            {
                "factor_build_ms": start.elapsed_time(factor_end),
                "clone_ms": factor_end.elapsed_time(clone_end),
                "replay_ms": clone_end.elapsed_time(replay_end),
                "inclusive_ms": start.elapsed_time(replay_end),
            }
        )
        del factors, output
    return {
        "batch": int(vectors.shape[0]),
        "shape": list(vectors.shape),
        "samples": rows,
        "medians_ms": {
            name: statistics.median(row[name] for row in rows)
            for name in rows[0]
        },
    }


@torch.no_grad()
def core_checks(data, exact, vectors, reflectors):
    production_stage = ORIGINAL_REPLAY(vectors, reflectors)
    candidate_stage = candidate_replay(vectors, reflectors)
    with patched():
        candidate_exact = sub._e549_owned_exact1024(exact)
    production_exact = sub._e549_owned_exact1024(exact)
    torch.cuda.synchronize()
    result = {
        "stage_max_abs_difference": float(
            (candidate_stage - production_stage).abs().amax().item()
        ),
        "stage_bitwise_equal": bool(
            torch.equal(candidate_stage, production_stage)
        ),
        "production_exact_checker": check_implementation(
            exact, production_exact
        ),
        "candidate_exact_checker": check_implementation(
            exact, candidate_exact
        ),
    }
    del production_stage, candidate_stage, production_exact, candidate_exact
    return result


@torch.no_grad()
def parent_checks(data):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
    }
    del production, candidate
    return result


@torch.no_grad()
def evaluate(stage_pairs: int, parent_pairs: int, phase_repeats: int):
    observed_hash = submission_hash()
    if observed_hash != FROZEN_HASH:
        raise RuntimeError(
            f"submission hash changed: expected {FROZEN_HASH}, got {observed_hash}"
        )
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW541 requires the default CUDA queue")

    actual = matrix_for(DECLARED_SEED)
    mask, counts = exact_mask(actual)
    exact = actual[mask].contiguous()
    vectors, reflectors, capture_checker = capture_replay(actual)
    phase = profile_current(vectors, reflectors, phase_repeats)
    stage = strict_pairs(
        lambda: ORIGINAL_REPLAY(vectors, reflectors),
        lambda: candidate_replay(vectors, reflectors),
        stage_pairs,
    )
    checks = core_checks(actual, exact, vectors, reflectors)
    isolated_gate = (
        stage["paired_improvement_fraction"] >= 0.10
        and checks["candidate_exact_checker"][0]
    )
    result = {
        "submission_sha256": observed_hash,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "submission_modified": False,
        "counts": counts,
        "capture_parent_checker": capture_checker,
        "current_phase_profile": phase,
        "prior_art": {
            "e439": "current tile32/warps2/factor-warps2 was the prior Triton winner",
            "e438_ncu": "old tile64/warps8: 255 registers, 12.5% occupancy, ~29% compute/memory, latency limited",
            "cuda_replay": "n512 persistent CUDA WMMA regressed; no prior n1024 operator-precompute candidate",
        },
        "candidate": "precompute fixed H64=I-V*T^T*V^T; replay one dot instead of three",
        "candidate_changes": {
            "dependency_dots_per_block": "3 -> 1",
            "operator_reuse": "one build shared across 32 output-column tiles",
            "auxiliary_streams_or_events": False,
        },
        "stage_timing": stage,
        "core_checks": checks,
        "isolated_gate_ge_10pct_and_core": isolated_gate,
        "parent_timing": None,
        "parent_checks": None,
        "rotations": [],
    }
    if isolated_gate:
        result["parent_checks"] = parent_checks(actual)
        result["parent_timing"] = strict_pairs(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            parent_pairs,
        )
        for global_seed in ROTATIONS:
            declared = _combine(DECLARED_SEED, global_seed)
            data = matrix_for(declared)
            row = {
                "global_seed": global_seed,
                "declared_seed": declared,
                "evaluator_seed": benchmark_input_seed(declared),
                "checks": parent_checks(data),
            }
            result["rotations"].append(row)
            print(
                "rotation", global_seed, row["checks"]["candidate"][0],
                flush=True,
            )
            del data
    all_checks = (
        result["parent_checks"] is not None
        and result["parent_checks"]["production"][0]
        and result["parent_checks"]["candidate"][0]
        and all(
            row["checks"]["production"][0]
            and row["checks"]["candidate"][0]
            for row in result["rotations"]
        )
    )
    parent_gate = (
        result["parent_timing"] is not None
        and result["parent_timing"]["paired_improvement_fraction"] >= 0.005
        and result["parent_timing"]["candidate_faster_pairs"]
        >= 0.75 * parent_pairs
    )
    result["gate"] = {
        "isolated_ge_10_percent": isolated_gate,
        "parent_ge_half_percent_and_consistent": parent_gate,
        "actual_and_four_rotations_all_check": all_checks,
        "passed": bool(isolated_gate and parent_gate and all_checks),
    }
    result["decision"] = (
        "promote E549 route-local operator replay"
        if result["gate"]["passed"]
        else "close E549 replay candidate"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-pairs", type=int, default=24)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument("--phase-repeats", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw541_e549_precomputed_operator.json",
    )
    args = parser.parse_args()
    result = evaluate(
        args.stage_pairs, args.parent_pairs, args.phase_repeats
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "phase": result["current_phase_profile"]["medians_ms"],
                "stage": result["stage_timing"],
                "core": result["core_checks"],
                "gate": result["gate"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
