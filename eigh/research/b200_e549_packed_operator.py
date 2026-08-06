"""Active-ownership study for E549's n1024 H64 operator replay.

The production builder launches the full 32x32 ``(window, spatial)`` square
for every matrix, although only the lower triangular 528 pairs are consumed.
This research-only candidate gives one CTA to each consumed pair.  The final
variant preserves the production square workspace strides and the production
replay kernel exactly: only builder ownership changes.  A compact-workspace
variant is retained for comparison; it saves 252 MB of virtual workspace but
slightly slows replay because triangular addresses lose the original regular
strides.  This is the low-risk prerequisite for a future CUDA cluster-
multicast implementation: inactive producer CTAs are removed before DSM.

No production source is modified and no auxiliary CUDA stream is created.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "e32721d57d742e5df45f1cad3a6ed5e6a80bfee4cb3a7246864b3ecdcb324e64"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
PACKED_OPERATORS = 32 * 33 // 2
ORIGINAL_REPLAY = sub._e549_sparse_wy1024_replay


@triton.jit
def _packed_build_band32_sparse_wy1024(
    reflectors, operators, packed_layout: tl.constexpr
):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    # packed ids [w(w+1)/2, (w+1)(w+2)/2) belong to window w.
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2

    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 1021 - window_id * 32
    column = high_column - rank
    active = column >= 0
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
    if packed_layout:
        operator_base = (batch * 528 + packed_id) * 64 * 64
    else:
        operator_base = (
            (batch * 32 + window_id) * 32 + spatial_block
        ) * 64 * 64
    tl.store(
        operators + operator_base + operator_row * 64 + operator_col,
        operator,
    )


@triton.jit
def _packed_band32_sparse_wy1024_replay(
    q, operators, block_cols: tl.constexpr
):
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
        block_limit = window_id + 1
        packed_window_base = window_id * (window_id + 1) // 2
        for spatial_block in tl.range(0, block_limit):
            union_start = high_column - 30 + spatial_block * 32
            packed_id = packed_window_base + spatial_block
            operator_base = (
                batch * 528 + packed_id
            ) * 64 * 64
            operator = tl.load(
                operators
                + operator_base
                + operator_row * 64
                + operator_col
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
def packed_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, PACKED_OPERATORS, 64, 64),
        device=vectors.device,
        dtype=torch.float32,
    )
    _packed_build_band32_sparse_wy1024[(batch, PACKED_OPERATORS)](
        reflectors,
        operators,
        packed_layout=True,
        num_warps=2,
        num_stages=1,
    )
    output = vectors.clone()
    _packed_band32_sparse_wy1024_replay[(batch, 32)](
        output,
        operators,
        block_cols=32,
        num_warps=2,
        num_stages=1,
    )
    return output


@torch.no_grad()
def active_builder_replay(
    vectors: torch.Tensor, reflectors: torch.Tensor
):
    """Remove inactive builder CTAs while preserving replay byte-for-byte."""
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64),
        device=vectors.device,
        dtype=torch.float32,
    )
    _packed_build_band32_sparse_wy1024[(batch, PACKED_OPERATORS)](
        reflectors,
        operators,
        packed_layout=False,
        num_warps=2,
        num_stages=1,
    )
    output = vectors.clone()
    sub._e549_band32_sparse_wy1024_replay[(batch, 32)](
        output,
        operators,
        block_cols=32,
        num_warps=2,
        num_stages=1,
    )
    return output


def submission_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(declared_seed: int):
    return generate_input(
        60,
        1024,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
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
    exact = ~(dense | repeated | clustered)
    return exact, {
        "dense": int(dense.sum().item()),
        "repeated": int(repeated.sum().item()),
        "clustered": int(clustered.sum().item()),
        "exact": int(exact.sum().item()),
    }


@contextmanager
def patched():
    sub._e549_sparse_wy1024_replay = active_builder_replay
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
    checker = check_implementation(data, output)
    del output
    if "vectors" not in captured:
        raise RuntimeError("actual mixed1024 did not reach E549 replay")
    return captured["vectors"], captured["reflectors"], checker


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def strict_pairs(production, candidate, pairs):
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
        print(
            f"pair={pair + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} "
            f"saving={savings[-1]:.6f}",
            flush=True,
        )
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
def component_profile(vectors, reflectors, repeats):
    batch = vectors.shape[0]
    rows = {"production": [], "candidate": []}
    for _ in range(2):
        ORIGINAL_REPLAY(vectors, reflectors)
        active_builder_replay(vectors, reflectors)
    torch.cuda.synchronize()
    for repeat in range(repeats):
        for label in (("production", "candidate") if repeat % 2 == 0 else ("candidate", "production")):
            clear_l2_cache()
            start = torch.cuda.Event(enable_timing=True)
            build_end = torch.cuda.Event(enable_timing=True)
            clone_end = torch.cuda.Event(enable_timing=True)
            replay_end = torch.cuda.Event(enable_timing=True)
            start.record()
            if label == "production":
                operators = torch.empty(
                    (batch, 32, 32, 64, 64),
                    device=vectors.device,
                    dtype=torch.float32,
                )
                sub._e549_build_band32_sparse_wy1024[(batch, 32, 32)](
                    reflectors, operators, num_warps=2, num_stages=1
                )
            else:
                operators = torch.empty(
                    (batch, 32, 32, 64, 64),
                    device=vectors.device,
                    dtype=torch.float32,
                )
                _packed_build_band32_sparse_wy1024[(batch, PACKED_OPERATORS)](
                    reflectors,
                    operators,
                    packed_layout=False,
                    num_warps=2,
                    num_stages=1,
                )
            build_end.record()
            output = vectors.clone()
            clone_end.record()
            if label == "production":
                sub._e549_band32_sparse_wy1024_replay[(batch, 32)](
                    output,
                    operators,
                    block_cols=32,
                    num_warps=2,
                    num_stages=1,
                )
            else:
                sub._e549_band32_sparse_wy1024_replay[(batch, 32)](
                    output,
                    operators,
                    block_cols=32,
                    num_warps=2,
                    num_stages=1,
                )
            replay_end.record()
            replay_end.synchronize()
            rows[label].append(
                {
                    "builder_ms": float(start.elapsed_time(build_end)),
                    "clone_ms": float(build_end.elapsed_time(clone_end)),
                    "replay_ms": float(clone_end.elapsed_time(replay_end)),
                    "total_ms": float(start.elapsed_time(replay_end)),
                }
            )
            del operators, output
    return {
        label: {
            "samples": values,
            "medians_ms": {
                key: statistics.median(row[key] for row in values)
                for key in values[0]
            },
        }
        for label, values in rows.items()
    }


@torch.no_grad()
def stage_checks(vectors, reflectors):
    production = ORIGINAL_REPLAY(vectors, reflectors)
    candidate = active_builder_replay(vectors, reflectors)
    torch.cuda.synchronize()
    result = {
        "bitwise_equal": bool(torch.equal(production, candidate)),
        "max_abs_difference": float((production - candidate).abs().amax().item()),
    }
    del production, candidate
    return result


@torch.no_grad()
def parent_checks(data):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
        "bitwise_equal": bool(
            torch.equal(production[0], candidate[0])
            and torch.equal(production[1], candidate[1])
        ),
        "max_abs_vector_difference": float(
            (production[0] - candidate[0]).abs().amax().item()
        ),
        "max_abs_value_difference": float(
            (production[1] - candidate[1]).abs().amax().item()
        ),
    }
    del production, candidate
    return result


def environment_audit():
    observed_hash = submission_hash()
    if observed_hash != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift: expected {EXPECTED_HASH}, got {observed_hash}"
        )
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(
            f"wrong physical GPU: expected {EXPECTED_GPU_UUID}, got {uuid}"
        )
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
    }


@torch.no_grad()
def evaluate(stage_pairs, parent_pairs, phase_repeats):
    environment = environment_audit()
    actual = matrix_for(DECLARED_SEED)
    mask, counts = exact_mask(actual)
    vectors, reflectors, capture_checker = capture_replay(actual)

    components = component_profile(vectors, reflectors, phase_repeats)
    checks = stage_checks(vectors, reflectors)
    stage = strict_pairs(
        lambda: ORIGINAL_REPLAY(vectors, reflectors),
        lambda: active_builder_replay(vectors, reflectors),
        stage_pairs,
    )
    stage_gate = (
        checks["bitwise_equal"]
        and stage["median_paired_saving_ms"] >= 0.25
    )

    correctness = {"actual": None, "rotations": []}
    parent_timing = None
    if stage_gate:
        correctness["actual"] = parent_checks(actual)
        for global_seed in ROTATIONS:
            declared = _combine(DECLARED_SEED, global_seed)
            rotated = matrix_for(declared)
            row = {
                "global_seed": global_seed,
                "declared_seed": declared,
                "evaluator_seed": benchmark_input_seed(declared),
                "checks": parent_checks(rotated),
            }
            correctness["rotations"].append(row)
            print(
                f"rotation={global_seed} "
                f"candidate={row['checks']['candidate'][0]} "
                f"bitwise={row['checks']['bitwise_equal']}",
                flush=True,
            )
            del rotated
        strict_all = (
            correctness["actual"]["production"][0]
            and correctness["actual"]["candidate"][0]
            and correctness["actual"]["bitwise_equal"]
            and all(
                row["checks"]["production"][0]
                and row["checks"]["candidate"][0]
                and row["checks"]["bitwise_equal"]
                for row in correctness["rotations"]
            )
        )
        if strict_all:
            parent_timing = strict_pairs(
                lambda: parent(actual, False),
                lambda: parent(actual, True),
                parent_pairs,
            )
    else:
        strict_all = False

    production_workspace = 31 * 32 * 32 * 64 * 64 * 4
    candidate_workspace = production_workspace
    operator_replay_reads = 31 * PACKED_OPERATORS * 32 * 64 * 64 * 4
    q_read_write = 31 * PACKED_OPERATORS * 32 * 64 * 32 * 4 * 2
    result = {
        "experiment": "B200_E549_active_builder_ownership",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": submission_hash(),
        "submission_modified": False,
        "environment": environment,
        "seed": {
            "declared": DECLARED_SEED,
            "evaluator": benchmark_input_seed(DECLARED_SEED),
        },
        "counts": counts,
        "capture_parent_checker": capture_checker,
        "shape_and_launch_ledger": {
            "vectors": list(vectors.shape),
            "reflectors": list(reflectors.shape),
            "production_builder_grid": [31, 32, 32],
            "production_builder_ctas": 31 * 32 * 32,
            "consumed_builder_ctas": 31 * PACKED_OPERATORS,
            "inactive_builder_ctas_removed": 31 * (32 * 32 - PACKED_OPERATORS),
            "candidate_builder_grid": [31, PACKED_OPERATORS],
            "replay_grid": [31, 32],
            "replay_dependency_dots_per_column_tile": PACKED_OPERATORS,
            "production_workspace_bytes": production_workspace,
            "candidate_workspace_bytes": candidate_workspace,
            "workspace_reduction_bytes": 0,
            "workspace_note": (
                "compact 268173312-byte variant was slower in replay; the "
                "winning variant preserves production square strides"
            ),
            "logical_operator_read_bytes": operator_replay_reads,
            "logical_q_read_write_bytes": q_read_write,
            "precision_and_order": "unchanged ieee Gram/build and TF32x3 H64/replay dots",
        },
        "component_profile": components,
        "stage_checks": checks,
        "stage_timing": stage,
        "stage_gate": {
            "requires_bitwise": True,
            "requires_median_paired_saving_ms": 0.25,
            "passed": stage_gate,
        },
        "strict_actual_and_rotations": correctness,
        "strict_all": strict_all,
        "parent_timing": parent_timing,
        "parent_ran_only_after_stage_and_strict": True,
        "cuda_followup_assessment": {
            "cluster_multicast": (
                "H64 is reused by 32 column CTAs, but a CUDA cluster version "
                "must reproduce TF32x3 MMA bitwise and synchronize 528 "
                "overlapping in-place row updates; packed ownership is the "
                "safe prerequisite, not a mechanical Triton-to-CUDA port"
            ),
            "tma": (
                "Q tiles overlap between consecutive operators, so async "
                "stores require an explicit wait before the next load; H64 "
                "is affine and multicastable, reflector gathers are not"
            ),
        },
        "decision": (
            "candidate reached parent gate"
            if parent_timing is not None
            else "reject before parent32"
        ),
    }
    if submission_hash() != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-pairs", type=int, default=24)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument("--phase-repeats", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/b200_e549_active_builder.json",
    )
    args = parser.parse_args()
    result = evaluate(args.stage_pairs, args.parent_pairs, args.phase_repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "components": result["component_profile"],
                "stage_checks": result["stage_checks"],
                "stage_timing": result["stage_timing"],
                "stage_gate": result["stage_gate"],
                "strict_all": result["strict_all"],
                "parent_timing": result["parent_timing"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
