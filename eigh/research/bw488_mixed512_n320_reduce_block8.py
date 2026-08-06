"""Gate an eight-reflector n320 reduction panel on pooled mixed512 dense.

The production reducer accumulates four Householder reflectors before each
trailing-triangle write.  This research-only variant expands the same FP32
algebra to eight reflectors, retaining single-CTA ownership, the production
n320 solve/replay, and the outer n512 Newton correction.  ``submission.py``
is never edited and no secondary CUDA stream is used.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import inspect
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = (
    "e32721d57d742e5df45f1cad3a6ed5e6a80bfee4cb3a7246864b3ecdcb324e64"
)
DECLARED_SEED = 770001
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
STAGE_GATE_MS = 0.20
PARENT_GATE_FRACTION = 0.005
NAME = "bw488_e147_reduce320_block8"
N = 320
B = 8
TRI = N * (N + 1) // 2
SHARED_BYTES = (TRI + 2 * B * N + N + 32 + 2 * B) * 4
ORIGINAL_LEAF = sub.owned_eigh_n320


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


@functools.cache
def block8_kernel():
    source = sub._e147_reduce320_source()
    old_constant = "constexpr int N=320,TRI=N*(N+1)/2,B=4;"
    new_constant = "constexpr int N=320,TRI=N*(N+1)/2,B=8;"
    if source.count(old_constant) != 1:
        raise RuntimeError("n320 block4 constant changed")
    if source.count(sub._E147_REDUCE320_NAME) != 1:
        raise RuntimeError("n320 reducer symbol count changed")
    source = source.replace(old_constant, new_constant, 1)
    source = source.replace(sub._E147_REDUCE320_NAME, NAME, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def candidate_leaf(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, N), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty(
        (batch, 5), device=matrix.device, dtype=torch.int64
    )
    block8_kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=SHARED_BYTES,
    )
    sub._e147_solve320_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (
            saved,
            diagonal,
            off_diagonal,
            vectors,
            values,
            timers,
        ),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextlib.contextmanager
def leaf_variant(candidate: bool):
    sub.owned_eigh_n320 = candidate_leaf if candidate else ORIGINAL_LEAF
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF


@torch.no_grad()
def dense_stage(matrix: torch.Tensor, candidate: bool):
    with leaf_variant(candidate):
        return sub.mixed_dense_fast(matrix)


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with leaf_variant(candidate):
        return sub.custom_kernel(matrix)


def matrix_for(declared_seed: int):
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


@torch.no_grad()
def capture_unified(actual: torch.Tensor):
    original = sub.mixed_dense_fast
    captured = {}

    def wrapper(matrix: torch.Tensor, *, hybrid_solver=None):
        captured["matrix"] = matrix.detach().clone()
        return original(matrix, hybrid_solver=hybrid_solver)

    sub.mixed_dense_fast = wrapper
    try:
        output = sub.custom_kernel(actual)
        del output
        torch.cuda.synchronize()
    finally:
        sub.mixed_dense_fast = original
    if "matrix" not in captured:
        raise RuntimeError("mixed_dense_fast input was not captured")
    return captured["matrix"]


@torch.no_grad()
def capture_projected(unified: torch.Tensor):
    captured = {}

    def wrapper(matrix: torch.Tensor):
        captured["matrix"] = matrix.detach().clone()
        return ORIGINAL_LEAF(matrix)

    sub.owned_eigh_n320 = wrapper
    try:
        output = sub.mixed_dense_fast(unified)
        del output
        torch.cuda.synchronize()
    finally:
        sub.owned_eigh_n320 = ORIGINAL_LEAF
    if "matrix" not in captured:
        raise RuntimeError("owned n320 input was not captured")
    return captured["matrix"]


def timed_once(function) -> float:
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
def alternating_pairs(production, candidate, pairs: int, label: str):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair_index in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if pair_index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for name, function in arms:
            row[name] = timed_once(function)
            samples[name].append(row[name])
        saving = row["production"] - row["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_saving,
        "paired_improvement_fraction": paired_saving / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def checker(function, matrix: torch.Tensor):
    try:
        output = function()
        torch.cuda.synchronize()
        result = check_implementation(matrix, output)
        del output
        return result
    except Exception as error:
        torch.cuda.synchronize()
        return False, repr(error)


@torch.no_grad()
def full_checks(matrix: torch.Tensor):
    return {
        "production": checker(lambda: parent(matrix, False), matrix),
        "candidate": checker(lambda: parent(matrix, True), matrix),
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
    props = torch.cuda.get_device_properties(device)
    shared_limit = int(props.shared_memory_per_block_optin)
    if SHARED_BYTES > shared_limit:
        raise RuntimeError(
            f"block8 needs {SHARED_BYTES} shared bytes, device allows {shared_limit}"
        )

    # Compile before capture/timing and verify source did not move meanwhile.
    block8_kernel()
    require_hash("after_compile")
    actual = matrix_for(DECLARED_SEED)
    unified = capture_unified(actual)
    projected = capture_projected(unified)
    if unified.shape != (331, 512, 512):
        raise RuntimeError(f"unexpected pooled shape {unified.shape}")
    if projected.shape != (331, 320, 320):
        raise RuntimeError(f"unexpected n320 shape {projected.shape}")

    leaf_checks = {
        "production": checker(lambda: ORIGINAL_LEAF(projected), projected),
        "candidate": checker(lambda: candidate_leaf(projected), projected),
    }
    stage_checks = {
        "production": checker(
            lambda: dense_stage(unified, False), unified
        ),
        "candidate": checker(
            lambda: dense_stage(unified, True), unified
        ),
    }
    stage_timing = alternating_pairs(
        lambda: dense_stage(unified, False),
        lambda: dense_stage(unified, True),
        STAGE_PAIRS,
        "stage",
    )
    require_hash("after_stage")

    actual_checks = full_checks(actual)
    rotations = []
    for global_seed in ROTATIONS:
        declared_seed = _combine(DECLARED_SEED, global_seed)
        matrix = matrix_for(declared_seed)
        checks = full_checks(matrix)
        row = {
            "global_seed": global_seed,
            "declared_seed": declared_seed,
            "effective_seed": benchmark_input_seed(declared_seed),
            "checks": checks,
        }
        rotations.append(row)
        print(f"rotation={global_seed} checks={checks}", flush=True)
        del matrix
        require_hash(f"rotation_{global_seed}")

    all_strict = bool(
        stage_checks["candidate"][0]
        and actual_checks["candidate"][0]
        and all(row["checks"]["candidate"][0] for row in rotations)
    )
    stage_gate = bool(
        stage_timing["paired_saving_median_ms"] >= STAGE_GATE_MS
        and all_strict
    )
    parent_timing = None
    if stage_gate:
        parent_timing = alternating_pairs(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            PARENT_PAIRS,
            "parent",
        )
        require_hash("after_parent")

    parent_gate = bool(
        parent_timing is not None
        and parent_timing["paired_improvement_fraction"]
        >= PARENT_GATE_FRACTION
    )
    decision = (
        "PROMOTE_FOR_INTEGRATION"
        if stage_gate and parent_gate
        else (
            "REJECT_STRICT_FAILURE"
            if not all_strict
            else (
                "REJECT_STAGE_BELOW_0.20MS"
                if not stage_gate
                else "REJECT_PARENT_BELOW_0.5_PERCENT"
            )
        )
    )
    result = {
        "experiment": "BW488_mixed512_n320_reduce_block8",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_stream_verified": True,
            "shared_memory_per_block_optin": shared_limit,
        },
        "candidate": {
            "production_panel": 4,
            "candidate_panel": B,
            "threads": 1024,
            "single_cta_ownership_retained": True,
            "candidate_shared_bytes": SHARED_BYTES,
            "production_solve_replay_retained": True,
            "outer_newton_retained": True,
        },
        "actual": {
            "declared_seed": DECLARED_SEED,
            "effective_seed": benchmark_input_seed(DECLARED_SEED),
            "unified_shape": list(unified.shape),
            "projected_shape": list(projected.shape),
        },
        "fresh_profile_medians_ms": {
            "mixed_dense_fast_total": 10.772224,
            "mixed_qr_active": 1.930304,
            "owned_n320_reduce": 4.687872,
            "owned_n320_solve": 2.254080,
            "owned_n320_replay": 0.754880,
            "outer_newton_total": 0.416000,
        },
        "leaf_checks": leaf_checks,
        "leaf_checks_are_diagnostic_only": (
            "production itself misses the standalone projected-n320 checker; "
            "the required mixed stage and full parent checks are authoritative"
        ),
        "stage_checks": stage_checks,
        "stage_timing": stage_timing,
        "actual_checks": actual_checks,
        "rotations": rotations,
        "gates": {
            "all_candidate_checks_strict": all_strict,
            "stage_paired_saving_ge_0.20ms": (
                stage_timing["paired_saving_median_ms"] >= STAGE_GATE_MS
            ),
            "parent_was_run": parent_timing is not None,
            "parent_paired_improvement_ge_0.5_percent": parent_gate,
        },
        "parent_timing": parent_timing,
        "decision": decision,
    }
    require_hash("finish")
    print("FINAL_RESULT_JSON")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
