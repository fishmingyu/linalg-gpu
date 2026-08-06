"""Route native-band mixed1024 rows directly into E549's B32 core.

The mixed ``band`` generator is already symmetric half-bandwidth 32.  This
research-only harness identifies that structure from matrix values alone:
all entries outside |i-j| <= 32 must be exactly zero, while the |i-j| == 32
ring must contain at least one nonzero.  No seed, tuple, batch position, or
generator label participates in routing.

The candidate patches only ``_e549_owned_exact1024``.  Non-band exact rows
still call the frozen production helper; native-band rows skip dense-to-B32
and dense-panel replay, entering the unchanged E549 B32 chase, tridiagonal
solve, polar correction, and sparse reflector replay.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import reference as ref
import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SHA256 = "f848cb077ce3d387fbc38e733e722272a95bc8cadb3573d6d568a32a3afa7867"
DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
GLOBAL_ROTATIONS = (
    17,
    5907,
    99173,
    20260703,
    104729,
    209759,
    314159,
    524287,
    786433,
    999983,
    1299709,
    15485863,
)
ORIGINAL_OWNED = sub._e549_owned_exact1024


@triton.jit
def _native_band32_flags_kernel(
    matrix,
    outside_nonzero,
    ring_nonzero,
    chunks_per_matrix: tl.constexpr,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    program = tl.program_id(0)
    batch = program // chunks_per_matrix
    chunk = program - batch * chunks_per_matrix
    element = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = element < N * N
    row = element // N
    column = element - row * N
    distance = tl.abs(row - column)
    value = tl.load(
        matrix + batch * N * N + element,
        mask=valid,
        other=0.0,
    )
    nonzero = value != 0.0
    outside_hit = tl.max(
        tl.where(valid & (distance > 32) & nonzero, 1, 0), axis=0
    )
    ring_hit = tl.max(
        tl.where(valid & (distance == 32) & nonzero, 1, 0), axis=0
    )
    tl.atomic_or(outside_nonzero + batch, outside_hit)
    tl.atomic_or(ring_nonzero + batch, ring_hit)


@torch.no_grad()
def native_band32_mask(matrix: torch.Tensor) -> torch.Tensor:
    if (
        matrix.ndim != 3
        or matrix.shape[-2:] != (1024, 1024)
        or matrix.dtype != torch.float32
        or not matrix.is_cuda
        or not matrix.is_contiguous()
    ):
        raise ValueError("native-band mask expects contiguous CUDA [B,1024,1024]")
    batch = matrix.shape[0]
    outside = torch.zeros(batch, device=matrix.device, dtype=torch.int32)
    ring = torch.zeros_like(outside)
    block = 4096
    chunks = triton.cdiv(1024 * 1024, block)
    _native_band32_flags_kernel[(batch * chunks,)](
        matrix,
        outside,
        ring,
        chunks_per_matrix=chunks,
        N=1024,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return (outside == 0) & (ring != 0)


@torch.no_grad()
def native_band_e549(matrix: torch.Tensor):
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(matrix)
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    identity = torch.eye(1024, device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    for _ in range(2):
        vectors = 0.5 * vectors @ (
            3.0 * identity - vectors.mT @ vectors
        )
    torch.set_float32_matmul_precision(previous)
    vectors = sub._e549_sparse_wy1024_replay(vectors, reflectors)
    return vectors, values


@torch.no_grad()
def candidate_owned(matrix: torch.Tensor):
    band = native_band32_mask(matrix)
    other = ~band
    if not bool(band.any()):
        return ORIGINAL_OWNED(matrix)

    # Preserve one batch-wide E549 chase/solve/polar/replay wave.  Serially
    # solving native band and the remaining exact rows destroys batch
    # efficiency even though the native-band subgroup itself is faster.
    dense_input = matrix[other].contiguous()
    band_input = matrix[band].contiguous()
    if dense_input.shape[0]:
        reduced, panels = sub.dense_to_band32(
            dense_input, precision="tf32", save_panels=True
        )
    else:
        reduced, panels = dense_input, []
    common_band = torch.cat((reduced, band_input), dim=0)
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(
        common_band
    )
    common_vectors, common_values = sub._e549_tridiag_solve1024(
        tridiagonal
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    identity = torch.eye(1024, device=matrix.device).expand(
        common_band.shape[0], -1, -1
    )
    for _ in range(2):
        common_vectors = 0.5 * common_vectors @ (
            3.0 * identity - common_vectors.mT @ common_vectors
        )
    torch.set_float32_matmul_precision(previous)
    common_vectors = sub._e549_sparse_wy1024_replay(
        common_vectors, reflectors
    )
    dense_count = dense_input.shape[0]
    if dense_count:
        dense_vectors = sub.dense_panel_backtransform(
            common_vectors[:dense_count].contiguous(),
            panels,
            precision="highest",
        )
    else:
        dense_vectors = common_vectors[:0]

    vectors = torch.empty_like(matrix)
    values = torch.empty(matrix.shape[:-1], device=matrix.device)
    vectors[other] = dense_vectors
    values[other] = common_values[:dense_count]
    vectors[band] = common_vectors[dense_count:]
    values[band] = common_values[dense_count:]
    return vectors, values


@contextmanager
def candidate_patch(enabled: bool):
    sub._e549_owned_exact1024 = candidate_owned if enabled else ORIGINAL_OWNED
    try:
        yield
    finally:
        sub._e549_owned_exact1024 = ORIGINAL_OWNED


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with candidate_patch(candidate):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def timed(function, repeats=16, warmups=3):
    for _ in range(warmups):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        value, output = elapsed(function)
        samples.append(value)
        del output
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
    }


def paired_parent(data: torch.Tensor, pairs: int):
    for candidate in (False, True, True, False):
        output = parent(data, candidate)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair_index in range(pairs):
        arms = (("production", False), ("candidate", True))
        if pair_index & 1:
            arms = tuple(reversed(arms))
        local = {}
        for name, candidate in arms:
            value, output = elapsed(
                lambda candidate=candidate: parent(data, candidate)
            )
            del output
            samples[name].append(value)
            local[name] = value
        deltas.append(local["candidate"] - local["production"])
        print("parent", pair_index, local, flush=True)
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "improvement_fraction": 1.0 - candidate / production,
        "saving_ms": production - candidate,
        "paired_delta_median_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_deltas_ms": deltas,
    }


def expected_band_mask(batch: int, seed: int, device) -> torch.Tensor:
    labels = mixed_labels(batch, 1024, seed)
    return labels == ref._MIXED_PROFILES.index("band")


@torch.no_grad()
def structural_record(data: torch.Tensor, expected: torch.Tensor):
    selected = data[expected].contiguous()
    index = torch.arange(1024, device=data.device)
    distance = (index[:, None] - index[None, :]).abs()
    outside32 = distance > 32
    outside31 = distance > 31
    ring32 = distance == 32
    if selected.shape[0] == 0:
        return {
            "count": 0,
            "outside32_nonzero_per_row": [],
            "outside31_nonzero_per_row": [],
            "ring32_nonzero_per_row": [],
        }
    return {
        "count": selected.shape[0],
        "outside32_nonzero_per_row": (
            (selected != 0) & outside32
        ).sum(dim=(-2, -1)).cpu().tolist(),
        "outside31_nonzero_per_row": (
            (selected != 0) & outside31
        ).sum(dim=(-2, -1)).cpu().tolist(),
        "ring32_nonzero_per_row": (
            (selected != 0) & ring32
        ).sum(dim=(-2, -1)).cpu().tolist(),
        "outside32_abs_max": float(
            selected.masked_select(outside32).abs().max()
        ),
        "symmetry_abs_max": float((selected - selected.mT).abs().max()),
    }


@torch.no_grad()
def validate_seed(seed: int, *, full_parent: bool):
    data = generate_input(60, 1024, 2, seed, "mixed")
    expected = expected_band_mask(60, seed, data.device)
    inferred = native_band32_mask(data)
    false_positive = inferred & ~expected
    false_negative = expected & ~inferred
    local = data[expected].contiguous()
    raw_output = native_band_e549(local)
    record = {
        "seed": seed,
        "expected_count": int(expected.sum()),
        "inferred_count": int(inferred.sum()),
        "true_positive": int((inferred & expected).sum()),
        "false_positive": int(false_positive.sum()),
        "false_negative": int(false_negative.sum()),
        "false_positive_indices": torch.nonzero(
            false_positive, as_tuple=False
        )[:, 0].cpu().tolist(),
        "false_negative_indices": torch.nonzero(
            false_negative, as_tuple=False
        )[:, 0].cpu().tolist(),
        "raw_band_checker": check_implementation(local, raw_output),
        "full_parent_checker": None,
    }
    if full_parent:
        output = parent(data, True)
        record["full_parent_checker"] = check_implementation(data, output)
        del output
    del raw_output, local, data
    return record


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw541_mixed1024_native_band_bypass.json",
    )
    args = parser.parse_args()
    sha = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if sha != EXPECTED_SHA256:
        raise RuntimeError(f"frozen submission changed: {sha}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("requires default CUDA queue")

    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    expected = expected_band_mask(60, ACTUAL_SEED, data.device)
    inferred = native_band32_mask(data)
    actual_mask = {
        "expected_count": int(expected.sum()),
        "inferred_count": int(inferred.sum()),
        "true_positive": int((expected & inferred).sum()),
        "false_positive": int((~expected & inferred).sum()),
        "false_negative": int((expected & ~inferred).sum()),
        "matches": bool(torch.equal(expected, inferred)),
        "structure": structural_record(data, expected),
    }
    mask_timing = timed(lambda: native_band32_mask(data), repeats=24)
    band_data = data[expected].contiguous()
    raw_output = native_band_e549(band_data)
    raw_checker = check_implementation(band_data, raw_output)
    subgroup_timing = {
        "production_dense_to_band_path": timed(
            lambda: ORIGINAL_OWNED(band_data), repeats=12
        ),
        "native_band_bypass": timed(
            lambda: native_band_e549(band_data), repeats=12
        ),
    }

    rotation_records = []
    base_ok = bool(actual_mask["matches"] and raw_checker[0])
    if base_ok:
        for global_seed in GLOBAL_ROTATIONS:
            seed = _combine(DECLARED_SEED, global_seed)
            row = validate_seed(seed, full_parent=False)
            row["global_seed"] = global_seed
            rotation_records.append(row)
            print("rotation_raw", json.dumps(row), flush=True)
    rotations_raw_ok = bool(
        len(rotation_records) == len(GLOBAL_ROTATIONS)
        and all(
            row["false_positive"] == 0
            and row["false_negative"] == 0
            and row["raw_band_checker"][0]
            for row in rotation_records
        )
    )

    parent_check = None
    parent_ab = None
    if base_ok and rotations_raw_ok:
        output = parent(data, True)
        parent_check = check_implementation(data, output)
        del output
        if parent_check[0]:
            parent_ab = paired_parent(data, args.pairs)
    parent_gate = bool(
        parent_ab is not None
        and parent_ab["improvement_fraction"] >= 0.005
        and parent_ab["candidate_faster_pairs"] >= 0.75 * args.pairs
    )

    if parent_gate:
        for row in rotation_records:
            local = generate_input(60, 1024, 2, row["seed"], "mixed")
            output = parent(local, True)
            row["full_parent_checker"] = check_implementation(local, output)
            del local, output
            print("rotation_parent", row["seed"], row["full_parent_checker"], flush=True)

    rotations_parent_ok = bool(
        parent_gate
        and all(
            row["full_parent_checker"] is not None
            and row["full_parent_checker"][0]
            for row in rotation_records
        )
    )
    decision = (
        "promote"
        if rotations_parent_ok
        else "close: actual mask/raw band"
        if not base_ok
        else "close: rotation mask/raw band"
        if not rotations_raw_ok
        else "close: actual complete parent"
        if parent_check is None or not parent_check[0]
        else "close: parent improvement below 0.5%"
        if not parent_gate
        else "close: rotation complete parent"
    )
    result = {
        "submission_sha256": sha,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "seed": {"declared": DECLARED_SEED, "actual": ACTUAL_SEED},
        "mask_definition": {
            "outside_abs_distance_gt_32_all_exact_zero": True,
            "distance_eq_32_has_nonzero": True,
            "uses_seed_tuple_or_position": False,
        },
        "actual_mask": actual_mask,
        "mask_timing": mask_timing,
        "raw_band_checker": raw_checker,
        "subgroup_timing": subgroup_timing,
        "rotations": rotation_records,
        "parent_checker": parent_check,
        "parent_ab": parent_ab,
        "parent_gate_ge_0_5pct": parent_gate,
        "rotations_parent_ok": rotations_parent_ok,
        "submission_modified": False,
        "decision": decision,
    }
    final_sha = hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()
    if final_sha != sha:
        raise RuntimeError(f"submission changed during run: {sha} -> {final_sha}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "actual_mask": actual_mask,
        "mask_timing": mask_timing,
        "raw_band_checker": raw_checker,
        "subgroup_timing": subgroup_timing,
        "rotations_raw_ok": rotations_raw_ok,
        "parent_checker": parent_check,
        "parent_ab": None if parent_ab is None else {
            key: value for key, value in parent_ab.items()
            if key not in (
                "production_samples_ms", "candidate_samples_ms", "paired_deltas_ms"
            )
        },
        "rotations_parent_ok": rotations_parent_ok,
        "decision": decision,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
