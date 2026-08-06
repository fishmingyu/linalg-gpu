"""Independent GPU1 timing and ownership recheck for B200 E549.

This harness imports the research candidate but independently audits the
packed-id mapping, consumed operator bytes, default-stream use, stage24, and
parent32.  It deliberately does not repeat the primary script's four rotated
bitwise checks and writes to a distinct output artifact.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.b200_e549_packed_operator as study


EXPECTED_HASH = (
    "8f2427f318417db4eb3405983d41d7ec55e837921c57c9ee1c13a56eb470d2a4"
)
PRIMARY_BASELINE_HASH = (
    "e32721d57d742e5df45f1cad3a6ed5e6a80bfee4cb3a7246864b3ecdcb324e64"
)
EXPECTED_GPU1_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
STAGE_PAIRS = 24
PARENT_PAIRS = 32
OUTPUT = ROOT / "results/b200_e549_packed_operator_gpu1_recheck.json"
PRIMARY_OUTPUT = ROOT / "results/b200_e549_active_builder.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def environment_audit() -> dict:
    require_hash("environment")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != EXPECTED_GPU1_UUID:
        raise RuntimeError(
            f"wrong physical GPU1 UUID: expected {EXPECTED_GPU1_UUID}, got {uuid}"
        )
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
    candidate_source = inspect.getsource(study)
    return {
        "logical_index": device,
        "name": props.name,
        "uuid": uuid,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "candidate_constructs_cuda_stream": (
            "torch.cuda.Stream(" in candidate_source
            or "torch.cuda.stream(" in candidate_source
        ),
    }


def production_consumed_pairs() -> list[tuple[int, int]]:
    pairs = []
    for window in range(32):
        high_column = 1021 - window * 32
        low_column = max(0, high_column - 31)
        block_limit = (1024 - low_column - 2 + 31) // 32
        pairs.extend((window, spatial) for spatial in range(block_limit))
    return pairs


@torch.no_grad()
def packed_mapping() -> tuple[list[tuple[int, int]], dict]:
    packed_id = torch.arange(
        study.PACKED_OPERATORS, device="cuda", dtype=torch.int32
    )
    root = torch.sqrt((8 * packed_id + 1).to(torch.float32))
    window = ((root - 1.0) * 0.5).to(torch.int32)
    spatial = packed_id - window * (window + 1) // 2
    pairs = list(zip(window.cpu().tolist(), spatial.cpu().tolist()))
    return pairs, {
        "packed_id_min": 0,
        "packed_id_max": study.PACKED_OPERATORS - 1,
        "window_min": int(window.min().item()),
        "window_max": int(window.max().item()),
        "spatial_min": int(spatial.min().item()),
        "spatial_max": int(spatial.max().item()),
    }


@torch.no_grad()
def builder_operator_audit(reflectors: torch.Tensor) -> dict:
    batch = reflectors.shape[0]
    production_pairs = production_consumed_pairs()
    candidate_pairs, bounds = packed_mapping()
    expected_pairs = [
        (window, spatial)
        for window in range(32)
        for spatial in range(window + 1)
    ]
    production_set = set(production_pairs)
    candidate_set = set(candidate_pairs)
    expected_set = set(expected_pairs)

    production = torch.empty(
        (batch, 32, 32, 64, 64),
        device=reflectors.device,
        dtype=torch.float32,
    )
    candidate = torch.full_like(production, float("nan"))
    study.sub._e549_build_band32_sparse_wy1024[(batch, 32, 32)](
        reflectors,
        production,
        num_warps=2,
        num_stages=1,
    )
    study._packed_build_band32_sparse_wy1024[
        (batch, study.PACKED_OPERATORS)
    ](
        reflectors,
        candidate,
        packed_layout=False,
        num_warps=2,
        num_stages=1,
    )
    torch.cuda.synchronize()

    windows = torch.tensor(
        [pair[0] for pair in expected_pairs],
        device=reflectors.device,
        dtype=torch.long,
    )
    spatials = torch.tensor(
        [pair[1] for pair in expected_pairs],
        device=reflectors.device,
        dtype=torch.long,
    )
    production_consumed = production[:, windows, spatials]
    candidate_consumed = candidate[:, windows, spatials]
    consumed_bitwise = bool(
        torch.equal(production_consumed, candidate_consumed)
    )
    consumed_max_abs = float(
        (production_consumed - candidate_consumed).abs().amax().item()
    )

    inactive_mask = torch.ones(
        (32, 32), device=reflectors.device, dtype=torch.bool
    )
    inactive_mask[windows, spatials] = False
    candidate_inactive = candidate[:, inactive_mask]
    inactive_untouched = bool(torch.isnan(candidate_inactive).all().item())
    result = {
        "packed_operator_count": study.PACKED_OPERATORS,
        "production_consumed_count": len(production_pairs),
        "candidate_mapping_count": len(candidate_pairs),
        "candidate_mapping_unique_count": len(candidate_set),
        "expected_triangular_count": len(expected_pairs),
        "production_equals_expected_set": production_set == expected_set,
        "candidate_equals_expected_set": candidate_set == expected_set,
        "production_equals_candidate_set": production_set == candidate_set,
        "candidate_has_no_duplicate_pairs": (
            len(candidate_pairs) == len(candidate_set)
        ),
        "mapping_bounds": bounds,
        "consumed_operator_bytes_bitwise": consumed_bitwise,
        "consumed_operator_max_abs_difference": consumed_max_abs,
        "candidate_inactive_496_slots_untouched": inactive_untouched,
        "production_grid_pairs": 32 * 32,
        "inactive_pairs_removed": 32 * 32 - study.PACKED_OPERATORS,
    }
    del (
        production,
        candidate,
        production_consumed,
        candidate_consumed,
        candidate_inactive,
    )
    return result


def primary_strict_record() -> dict:
    if not PRIMARY_OUTPUT.exists():
        raise RuntimeError(f"missing primary strict artifact: {PRIMARY_OUTPUT}")
    raw = PRIMARY_OUTPUT.read_bytes()
    result = json.loads(raw)
    return {
        "path": str(PRIMARY_OUTPUT.relative_to(ROOT)),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "submission_sha256": result["submission_sha256_before"],
        "strict_all": bool(result["strict_all"]),
        "rotation_count": len(
            result["strict_actual_and_rotations"]["rotations"]
        ),
        "all_rotations_bitwise": all(
            row["checks"]["bitwise_equal"]
            for row in result["strict_actual_and_rotations"]["rotations"]
        ),
    }


@torch.no_grad()
def main() -> None:
    environment_before = environment_audit()
    primary = primary_strict_record()
    if primary["submission_sha256"] != PRIMARY_BASELINE_HASH:
        raise RuntimeError("primary strict artifact baseline is unexpected")
    if not primary["strict_all"] or not primary["all_rotations_bitwise"]:
        raise RuntimeError("primary actual+rotation bitwise gate did not pass")

    actual = study.matrix_for(study.DECLARED_SEED)
    vectors, reflectors, capture_checker = study.capture_replay(actual)
    mapping = builder_operator_audit(reflectors)
    required_mapping_checks = (
        mapping["production_equals_expected_set"]
        and mapping["candidate_equals_expected_set"]
        and mapping["production_equals_candidate_set"]
        and mapping["candidate_has_no_duplicate_pairs"]
        and mapping["consumed_operator_bytes_bitwise"]
        and mapping["candidate_inactive_496_slots_untouched"]
    )
    if not required_mapping_checks:
        raise RuntimeError(f"packed ownership audit failed: {mapping}")

    stage_checks = study.stage_checks(vectors, reflectors)
    if not stage_checks["bitwise_equal"]:
        raise RuntimeError(f"stage is not bitwise: {stage_checks}")
    stage_timing = study.strict_pairs(
        lambda: study.ORIGINAL_REPLAY(vectors, reflectors),
        lambda: study.active_builder_replay(vectors, reflectors),
        STAGE_PAIRS,
    )
    require_hash("after_stage24")

    actual_parent_checks = study.parent_checks(actual)
    if not (
        actual_parent_checks["production"][0]
        and actual_parent_checks["candidate"][0]
        and actual_parent_checks["bitwise_equal"]
    ):
        raise RuntimeError(
            f"actual parent bitwise/checker failed: {actual_parent_checks}"
        )
    parent_timing = study.strict_pairs(
        lambda: study.parent(actual, False),
        lambda: study.parent(actual, True),
        PARENT_PAIRS,
    )
    require_hash("after_parent32")

    environment_after = environment_audit()
    result = {
        "experiment": "B200_E549_packed_operator_GPU1_independent_recheck",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment_before": environment_before,
        "environment_after": environment_after,
        "no_secondary_stream": bool(
            environment_before["default_stream_verified"]
            and environment_after["default_stream_verified"]
            and not environment_before["candidate_constructs_cuda_stream"]
        ),
        "seed": {
            "declared": study.DECLARED_SEED,
            "evaluator": study.benchmark_input_seed(study.DECLARED_SEED),
        },
        "capture_parent_checker": capture_checker,
        "captured_vectors_shape": list(vectors.shape),
        "captured_reflectors_shape": list(reflectors.shape),
        "packed_mapping_audit": mapping,
        "mapping_gate_passed": required_mapping_checks,
        "stage_checks": stage_checks,
        "stage_timing": stage_timing,
        "actual_parent_checks": actual_parent_checks,
        "primary_actual_four_rotations_strict_reference": primary,
        "rotations_repeated_in_recheck": False,
        "parent_timing": parent_timing,
        "gates": {
            "stage_bitwise": stage_checks["bitwise_equal"],
            "stage_paired_saving_ge_0.25ms": (
                stage_timing["median_paired_saving_ms"] >= 0.25
            ),
            "actual_parent_bitwise": actual_parent_checks["bitwise_equal"],
            "primary_actual_four_rotations_strict_bitwise": (
                primary["strict_all"] and primary["all_rotations_bitwise"]
            ),
            "parent_paired_improvement_ge_0.5pct": (
                parent_timing["paired_improvement_fraction"] >= 0.005
            ),
        },
    }
    result["decision"] = (
        "GPU1_RECHECK_PASS"
        if all(result["gates"].values()) and required_mapping_checks
        else "GPU1_RECHECK_REJECT"
    )
    require_hash("finish")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("FINAL_RESULT")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
