"""Flatten active n512 sparse-WY builder ownership on B200.

Production launches a 16x16 square of builder programs per matrix, while the
unchanged replay consumes only 1+...+16 = 136 factor blocks.  The candidate
launches exactly those active pairs, maps a packed id back to
``(window, spatial)``, and writes the original square-stride factor address.
The production replay kernel is used verbatim.

Two captured waves are studied: mixed512's current band51 wave and the
batch32 n512 wave derived from dense2048's current leaf inputs through the
retained historical sparse-WY leaf.  Current dense2048 itself no longer calls
this replay; that routing fact is audited rather than hidden.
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


EXPECTED_HASH = "a5ac90f1a3a1e519d0f7d17c765ffccd70288b6cbcb180d8cf70bb8a08256177"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
MIXED_DECLARED = 770001
DENSE_DECLARED = 224466
ROTATIONS = (17, 5907, 99173, 20260703)
ACTIVE_PAIRS = 16 * 17 // 2
ORIGINAL_REPLAY = sub._e243_band32_sparse_wy_replay


@triton.jit
def _active_build_band32_sparse_wy512(reflectors, factors):
    batch = tl.program_id(0)
    packed_id = tl.program_id(1)
    root = tl.sqrt(tl.cast(8 * packed_id + 1, tl.float32))
    window_id = tl.cast((root - 1.0) * 0.5, tl.int32)
    spatial_block = packed_id - window_id * (window_id + 1) // 2
    local_row = tl.arange(0, 64)
    rank = tl.arange(0, 32)
    high_column = 509 - window_id * 32
    column = high_column - rank
    active = column >= 0
    reflector_lane = local_row[:, None] - (31 - rank[None, :])
    support = column[None, :] + 1 + spatial_block * 32
    reflector_mask = (
        active[None, :]
        & (reflector_lane >= 0)
        & (reflector_lane < 32)
        & (support + reflector_lane < 512)
    )
    address = (
        reflectors
        + batch * 512 * 16 * 64
        + (column[None, :] * 16 + spatial_block) * 64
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
    factor_base = (
        (batch * 16 + window_id) * 16 + spatial_block
    ) * 32 * 32
    tl.store(factors + factor_base + row * 32 + col, triangular)


@torch.no_grad()
def active_replay(vectors: torch.Tensor, reflectors: torch.Tensor):
    batch = vectors.shape[0]
    factors = torch.empty(
        (batch, 16, 16, 32, 32),
        device=vectors.device,
        dtype=torch.float32,
    )
    _active_build_band32_sparse_wy512[(batch, ACTIVE_PAIRS)](
        reflectors, factors, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    sub._e243_band32_sparse_wy_replay_kernel[(batch, 32)](
        output,
        reflectors,
        factors,
        block_cols=16,
        num_warps=2,
        num_stages=1,
    )
    return output


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"source drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def environment_audit():
    assert_hash("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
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


def matrix_for(case, declared):
    if case == "mixed512":
        return generate_input(
            640, 512, 2, benchmark_input_seed(declared), "mixed"
        )
    if case == "dense2048":
        return generate_input(
            8, 2048, 1, benchmark_input_seed(declared), "dense"
        )
    raise ValueError(case)


@contextmanager
def patched_replay():
    sub._e243_band32_sparse_wy_replay = active_replay
    try:
        yield
    finally:
        sub._e243_band32_sparse_wy_replay = ORIGINAL_REPLAY


def parent(data, candidate):
    if not candidate:
        return sub.custom_kernel(data)
    with patched_replay():
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_mixed(data):
    captures = []

    def wrapper(vectors, reflectors):
        captures.append((vectors.detach().clone(), reflectors.detach().clone()))
        return ORIGINAL_REPLAY(vectors, reflectors)

    sub._e243_band32_sparse_wy_replay = wrapper
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._e243_band32_sparse_wy_replay = ORIGINAL_REPLAY
    torch.cuda.synchronize()
    checker = check_implementation(data, output)
    del output
    candidates = [item for item in captures if item[0].shape[0] == 51]
    if len(candidates) != 1:
        raise RuntimeError(
            f"expected one mixed band51 replay capture, got {[list(x[0].shape) for x in captures]}"
        )
    return candidates[0], checker, len(captures)


@torch.no_grad()
def capture_dense_related(data):
    leaf_inputs = []
    replay_calls = []
    original_leaf = sub._e503_large_dense_recursive512_leaf

    def leaf_wrapper(leaves):
        leaf_inputs.append(leaves.detach().clone())
        return original_leaf(leaves)

    def replay_audit(vectors, reflectors):
        replay_calls.append((vectors.shape[0], vectors.shape[-1]))
        return ORIGINAL_REPLAY(vectors, reflectors)

    sub._e503_large_dense_recursive512_leaf = leaf_wrapper
    sub._e243_band32_sparse_wy_replay = replay_audit
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._e503_large_dense_recursive512_leaf = original_leaf
        sub._e243_band32_sparse_wy_replay = ORIGINAL_REPLAY
    torch.cuda.synchronize()
    checker = check_implementation(data, output)
    del output
    if len(leaf_inputs) != 1 or leaf_inputs[0].shape != (32, 512, 512):
        raise RuntimeError(
            f"unexpected dense2048 leaf inputs: {[list(x.shape) for x in leaf_inputs]}"
        )

    captures = []

    def capture_historical(vectors, reflectors):
        captures.append((vectors.detach().clone(), reflectors.detach().clone()))
        return ORIGINAL_REPLAY(vectors, reflectors)

    sub._e243_band32_sparse_wy_replay = capture_historical
    try:
        historical_output = sub._large_dense_owned_exact512_no_repair(
            leaf_inputs[0]
        )
    finally:
        sub._e243_band32_sparse_wy_replay = ORIGINAL_REPLAY
    torch.cuda.synchronize()
    del historical_output
    if len(captures) != 1 or captures[0][0].shape != (32, 512, 512):
        raise RuntimeError("failed to derive dense2048-related sparse-WY wave")
    routing = {
        "current_parent_e243_calls": len(replay_calls),
        "current_parent_e243_call_shapes": replay_calls,
        "current_leaf_input_shape": list(leaf_inputs[0].shape),
        "derived_via_retained_historical_leaf": True,
        "current_parent_potential_ms": 0.0 if not replay_calls else None,
    }
    return captures[0], checker, routing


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


def strict_pairs(production, candidate, pairs, label):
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
            f"{label} pair={pair + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} "
            f"saving={savings[-1]:+.6f}",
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
        "independent_improvement_fraction": 1.0 - candidate_median / production_median,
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
        active_replay(vectors, reflectors)
    torch.cuda.synchronize()
    for repeat in range(repeats):
        labels = (
            ("production", "candidate")
            if repeat % 2 == 0
            else ("candidate", "production")
        )
        for label in labels:
            clear_l2_cache()
            start = torch.cuda.Event(True)
            build_end = torch.cuda.Event(True)
            clone_end = torch.cuda.Event(True)
            replay_end = torch.cuda.Event(True)
            factors = torch.empty(
                (batch, 16, 16, 32, 32),
                device=vectors.device,
                dtype=torch.float32,
            )
            start.record()
            if label == "production":
                sub._e243_build_band32_sparse_wy_kernel[(batch, 16, 16)](
                    reflectors, factors, num_warps=2, num_stages=1
                )
            else:
                _active_build_band32_sparse_wy512[(batch, ACTIVE_PAIRS)](
                    reflectors, factors, num_warps=2, num_stages=1
                )
            build_end.record()
            output = vectors.clone()
            clone_end.record()
            sub._e243_band32_sparse_wy_replay_kernel[(batch, 32)](
                output,
                reflectors,
                factors,
                block_cols=16,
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
            del factors, output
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
def stage_result(vectors, reflectors, pairs, repeats, label):
    production = ORIGINAL_REPLAY(vectors, reflectors)
    candidate = active_replay(vectors, reflectors)
    torch.cuda.synchronize()
    checks = {
        "bitwise_equal": bool(torch.equal(production, candidate)),
        "max_abs_difference": float((production - candidate).abs().amax().item()),
    }
    del production, candidate
    components = component_profile(vectors, reflectors, repeats)
    timing = strict_pairs(
        lambda: ORIGINAL_REPLAY(vectors, reflectors),
        lambda: active_replay(vectors, reflectors),
        pairs,
        label,
    )
    return {
        "shape": list(vectors.shape),
        "checks": checks,
        "components": components,
        "timing": timing,
    }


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


@torch.no_grad()
def evaluate(stage_pairs, parent_pairs, component_repeats):
    environment = environment_audit()
    mixed_data = matrix_for("mixed512", MIXED_DECLARED)
    dense_data = matrix_for("dense2048", DENSE_DECLARED)
    mixed_capture, mixed_capture_checker, mixed_call_count = capture_mixed(
        mixed_data
    )
    dense_capture, dense_capture_checker, dense_routing = capture_dense_related(
        dense_data
    )
    assert_hash("after_captures")

    stages = {
        "mixed512_band51": stage_result(
            *mixed_capture,
            stage_pairs,
            component_repeats,
            "mixed512_band51",
        ),
        "dense2048_related_batch32": stage_result(
            *dense_capture,
            stage_pairs,
            component_repeats,
            "dense2048_batch32",
        ),
    }
    mixed_potential = stages["mixed512_band51"]["timing"][
        "median_paired_saving_ms"
    ]
    dense_potential = 0.0 if dense_routing["current_parent_e243_calls"] == 0 else stages[
        "dense2048_related_batch32"
    ]["timing"]["median_paired_saving_ms"]

    result = {
        "experiment": "B200_n512_active_builder_ownership",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after_captures": source_hash(),
        "submission_modified": False,
        "environment": environment,
        "launch_ledger": {
            "production_builder_grid_per_matrix": [16, 16],
            "production_ctas_per_matrix": 256,
            "consumed_ctas_per_matrix": ACTIVE_PAIRS,
            "inactive_ctas_removed_per_matrix": 256 - ACTIVE_PAIRS,
            "candidate_builder_grid": "(batch,136)",
            "factor_workspace_shape": "(batch,16,16,32,32), unchanged",
            "replay": "production kernel and launch unchanged",
        },
        "captures": {
            "mixed512": {
                "checker": mixed_capture_checker,
                "e243_call_count": mixed_call_count,
                "captured_shape": list(mixed_capture[0].shape),
            },
            "dense2048": {
                "checker": dense_capture_checker,
                "routing": dense_routing,
                "captured_historical_stage_shape": list(dense_capture[0].shape),
            },
        },
        "stages": stages,
        "parent_potential_ms": {
            "mixed512": mixed_potential,
            "dense2048_current": dense_potential,
        },
        "gate_threshold_ms": 0.20,
        "mixed_actual_checks": None,
        "mixed_rotations": [],
        "mixed_parent_timing": None,
        "dense_parent_not_run_reason": (
            "current dense2048 parent made zero _e243 replay calls"
            if dense_potential == 0.0
            else None
        ),
        "decision": "RUNNING",
    }

    mixed_stage_ok = (
        stages["mixed512_band51"]["checks"]["bitwise_equal"]
        and mixed_potential >= 0.20
    )
    if mixed_stage_ok:
        result["mixed_actual_checks"] = parent_checks(mixed_data)
        for global_seed in ROTATIONS:
            declared = _combine(MIXED_DECLARED, global_seed)
            rotated = matrix_for("mixed512", declared)
            row = {
                "global_seed": global_seed,
                "declared_seed": declared,
                "evaluator_seed": benchmark_input_seed(declared),
                "checks": parent_checks(rotated),
            }
            result["mixed_rotations"].append(row)
            print(
                f"rotation={global_seed} candidate={row['checks']['candidate'][0]} "
                f"bitwise={row['checks']['bitwise_equal']}",
                flush=True,
            )
            del rotated
        strict_all = (
            result["mixed_actual_checks"]["production"][0]
            and result["mixed_actual_checks"]["candidate"][0]
            and result["mixed_actual_checks"]["bitwise_equal"]
            and all(
                row["checks"]["production"][0]
                and row["checks"]["candidate"][0]
                and row["checks"]["bitwise_equal"]
                for row in result["mixed_rotations"]
            )
        )
        if strict_all:
            result["mixed_parent_timing"] = strict_pairs(
                lambda: parent(mixed_data, False),
                lambda: parent(mixed_data, True),
                parent_pairs,
                "mixed512_parent",
            )

    result["decision"] = (
        "PROMOTE_N512_ACTIVE_BUILDER"
        if result["mixed_parent_timing"] is not None
        and result["mixed_parent_timing"]["median_paired_saving_ms"] > 0.0
        else "NO_PROMOTION_GATE"
    )
    result["submission_sha256_at_finish"] = source_hash()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-pairs", type=int, default=24)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument("--component-repeats", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/b200_n512_active_builder.json",
    )
    args = parser.parse_args()
    result = evaluate(
        args.stage_pairs, args.parent_pairs, args.component_repeats
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "captures": result["captures"],
                "stages": result["stages"],
                "parent_potential_ms": result["parent_potential_ms"],
                "mixed_actual_checks": result["mixed_actual_checks"],
                "mixed_parent_timing": result["mixed_parent_timing"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
