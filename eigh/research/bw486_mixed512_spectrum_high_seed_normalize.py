"""Audit removal of the initial high-seed CQR in E484 mixed512 spectrum.

The five production CQRs are serially dependent and operate on distinct
matrices, so their Gram/Cholesky work cannot be shared or wavefront-batched.
This research-only candidate replaces only the initial high-complement seed
CQR with column normalization.  It preserves the later highest-precision low
projection, the second high CQR, the final complementary projector, and all
downstream leaf/post processing.  ``submission.py`` is never edited.
"""

from __future__ import annotations

import contextlib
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
STAGE_SAVING_GATE_MS = 0.20
PARENT_GATE_FRACTION = 0.005
ORIGINAL_PRE = sub._e484_mixed_spectrum_pre


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_hash(stage: str) -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission.py drift at {stage}: expected {EXPECTED_HASH}, "
            f"got {actual}"
        )


def build_candidate():
    source = inspect.getsource(ORIGINAL_PRE)
    source = source.replace(
        "def _e484_mixed_spectrum_pre(",
        "def bw486_mixed_spectrum_pre(",
        1,
    )
    old = """        high = high_operator.gather(
            2, high_indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
        high = _e084_cholesky_orthonormalize256(
            high, passes=1, ridge=1.0e-6
        )
        torch.set_float32_matmul_precision(\"highest\")
"""
    new = """        high = high_operator.gather(
            2, high_indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
        high = normalize_columns_(high)
        torch.set_float32_matmul_precision(\"highest\")
"""
    if source.count(old) != 1:
        raise RuntimeError(
            f"expected one initial-high CQR block, found {source.count(old)}"
        )
    source = source.replace(old, new, 1)
    namespace: dict[str, object] = {}
    exec(source, sub.__dict__, namespace)
    return namespace["bw486_mixed_spectrum_pre"]


CANDIDATE_PRE = build_candidate()


@contextlib.contextmanager
def pre_variant(candidate: bool):
    sub._e484_mixed_spectrum_pre = (
        CANDIDATE_PRE if candidate else ORIGINAL_PRE
    )
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE


@torch.no_grad()
def stage(matrix: torch.Tensor, candidate: bool):
    with pre_variant(candidate):
        return sub._e211_mixed_spectrum512(matrix)


@torch.no_grad()
def parent(matrix: torch.Tensor, candidate: bool):
    with pre_variant(candidate):
        return sub.custom_kernel(matrix)


def matrix_for(declared_seed: int):
    return generate_input(
        640,
        512,
        2,
        benchmark_input_seed(declared_seed),
        "mixed",
    )


def spectrum_group(matrix: torch.Tensor):
    mask = sub.mixed_profile_masks(matrix)["spectrum"]
    return matrix[mask].contiguous(), int(mask.sum().item())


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
def alternating_pairs(
    production_fn,
    candidate_fn,
    pairs: int,
    label: str,
):
    for function in (
        production_fn,
        candidate_fn,
        candidate_fn,
        production_fn,
    ):
        output = function()
        del output
    torch.cuda.synchronize()

    samples = {"production": [], "candidate": []}
    savings = []
    orders = []
    for pair_index in range(pairs):
        arms = (
            (("production", production_fn), ("candidate", candidate_fn))
            if pair_index % 2 == 0
            else (("candidate", candidate_fn), ("production", production_fn))
        )
        local = {}
        orders.append(",".join(name for name, _ in arms))
        for name, function in arms:
            local[name] = timed_once(function)
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )

    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "orders": orders,
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "independent_saving_ms": production_median - candidate_median,
        "paired_saving_median_ms": paired_saving,
        "paired_improvement_fraction": paired_saving / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def checker(function, matrix: torch.Tensor):
    output = function()
    torch.cuda.synchronize()
    result = check_implementation(matrix, output)
    del output
    return result


@torch.no_grad()
def parent_checks(matrix: torch.Tensor):
    return {
        "production": checker(lambda: parent(matrix, False), matrix),
        "candidate": checker(lambda: parent(matrix, True), matrix),
    }


def call_audit() -> dict:
    source = inspect.getsource(ORIGINAL_PRE)
    return {
        "production_cqr_call_count": source.count(
            "_e084_cholesky_orthonormalize256("
        ),
        "shared_gram_legal": False,
        "same_wave_batch_legal": False,
        "reason": (
            "three low calls form an operator/CQR chain; the first high call "
            "depends on the completed low range; the second high call depends "
            "on two highest-precision low projections"
        ),
        "candidate_scope": (
            "replace initial high coordinate-seed CQR only; retain the later "
            "high CQR and all operator/projection/post stages"
        ),
    }


@torch.no_grad()
def main() -> None:
    require_hash("start")
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError(
            f"non-default CUDA stream: {current_stream} != {default_stream}"
        )
    props = torch.cuda.get_device_properties(device)

    actual = matrix_for(DECLARED_SEED)
    spectrum, spectrum_count = spectrum_group(actual)
    if spectrum_count != 52:
        raise RuntimeError(
            f"expected actual spectrum52, got spectrum{spectrum_count}"
        )

    stage_checks = {
        "production": checker(lambda: stage(spectrum, False), spectrum),
        "candidate": checker(lambda: stage(spectrum, True), spectrum),
    }
    stage_timing = alternating_pairs(
        lambda: stage(spectrum, False),
        lambda: stage(spectrum, True),
        STAGE_PAIRS,
        "stage",
    )
    require_hash("after_stage")

    actual_checks = parent_checks(actual)
    rotations = []
    for global_seed in ROTATIONS:
        declared_seed = _combine(DECLARED_SEED, global_seed)
        matrix = matrix_for(declared_seed)
        checks = parent_checks(matrix)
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
        stage_timing["paired_saving_median_ms"] >= STAGE_SAVING_GATE_MS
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
        "experiment": "BW486_mixed512_spectrum_high_seed_normalize",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_stream_verified": True,
        },
        "actual": {
            "declared_seed": DECLARED_SEED,
            "effective_seed": benchmark_input_seed(DECLARED_SEED),
            "spectrum_count": spectrum_count,
        },
        "semantic_audit": call_audit(),
        "stage_checks": stage_checks,
        "stage_timing": stage_timing,
        "actual_checks": actual_checks,
        "rotations": rotations,
        "gates": {
            "all_candidate_stage_actual_four_rotations_strict": all_strict,
            "stage_paired_saving_ge_0.20ms": (
                stage_timing["paired_saving_median_ms"]
                >= STAGE_SAVING_GATE_MS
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
