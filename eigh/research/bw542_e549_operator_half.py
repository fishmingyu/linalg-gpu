"""Compress the integrated E549 H64 operator workspace to 16-bit storage.

H64 is still built in FP32.  The store quantizes it, replay widens it back to
FP32 immediately, and the existing TF32x3 dot is retained.  No stream,
schedule, tile, or mathematical dependency change is mixed into this test.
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
FROZEN_HASH = "f180b4d9cded7ea2c27aaf21204d5f6c7936facf09ed08cc9d7a6562d03d20a6"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_REPLAY = sub._e549_sparse_wy1024_replay


@triton.jit
def replay_widened_operators(q, operators, block_cols: tl.constexpr):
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
            operator_base = (
                (batch * 32 + window_id) * 32 + spatial_block
            ) * 64 * 64
            operator = tl.load(
                operators
                + operator_base
                + operator_row * 64
                + operator_col
            ).to(tl.float32)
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
def compressed_replay(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    dtype: torch.dtype,
):
    batch = vectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64),
        device=vectors.device,
        dtype=dtype,
    )
    # The integrated builder computes H64 in FP32; the typed output pointer
    # performs the only quantization in this candidate.
    sub._e549_build_band32_sparse_wy1024[(batch, 32, 32)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    output = vectors.clone()
    replay_widened_operators[(batch, 32)](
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
    exact = ~(dense | repeated | clustered)
    return exact, {
        "dense": int(dense.sum().item()),
        "repeated": int(repeated.sum().item()),
        "clustered": int(clustered.sum().item()),
        "exact": int(exact.sum().item()),
    }


@contextmanager
def patched(dtype):
    sub._e549_sparse_wy1024_replay = (
        lambda vectors, reflectors: compressed_replay(
            vectors, reflectors, dtype
        )
    )
    try:
        yield
    finally:
        sub._e549_sparse_wy1024_replay = ORIGINAL_REPLAY


def parent(data, dtype=None):
    if dtype is None:
        return sub.custom_kernel(data)
    with patched(dtype):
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
    return captured["vectors"], captured["reflectors"], checker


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
def core_checks(exact, vectors, reflectors, dtype):
    production_stage = ORIGINAL_REPLAY(vectors, reflectors)
    candidate_stage = compressed_replay(vectors, reflectors, dtype)
    production_exact = sub._e549_owned_exact1024(exact)
    with patched(dtype):
        candidate_exact = sub._e549_owned_exact1024(exact)
    torch.cuda.synchronize()
    identity = torch.eye(1024, device=vectors.device)
    result = {
        "dtype": str(dtype),
        "stage_max_abs_difference": float(
            (candidate_stage - production_stage).abs().amax().item()
        ),
        "candidate_stage_orthogonality_max": float(
            (candidate_stage.mT @ candidate_stage - identity)
            .abs()
            .amax()
            .item()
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
def parent_checks(data, dtype):
    production = parent(data)
    candidate = parent(data, dtype)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
    }
    del production, candidate
    return result


@torch.no_grad()
def evaluate(stage_pairs, parent_pairs):
    observed_hash = submission_hash()
    if observed_hash != FROZEN_HASH:
        raise RuntimeError(
            f"submission hash changed: expected {FROZEN_HASH}, got {observed_hash}"
        )
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW542 requires the default CUDA queue")

    actual = matrix_for(DECLARED_SEED)
    mask, counts = exact_mask(actual)
    exact = actual[mask].contiguous()
    vectors, reflectors, capture_checker = capture_replay(actual)

    variants = {}
    selected = None
    for dtype in (torch.float16, torch.bfloat16):
        label = "fp16" if dtype == torch.float16 else "bf16"
        checks = core_checks(exact, vectors, reflectors, dtype)
        timing = strict_pairs(
            lambda: ORIGINAL_REPLAY(vectors, reflectors),
            lambda dtype=dtype: compressed_replay(
                vectors, reflectors, dtype
            ),
            stage_pairs,
        )
        variants[label] = {
            "workspace_bytes_exact31": (
                vectors.shape[0] * 32 * 32 * 64 * 64
                * torch.empty((), dtype=dtype).element_size()
            ),
            "core_checks": checks,
            "stage_timing": timing,
        }
        numerical_good = checks["candidate_exact_checker"][0]
        if numerical_good:
            if timing["paired_improvement_fraction"] >= 0.08:
                selected = (label, dtype)
            # BF16 is allowed only when FP16 numerical correctness fails.
            break

    result = {
        "submission_sha256": observed_hash,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "submission_modified": False,
        "counts": counts,
        "capture_checker": capture_checker,
        "production_workspace_bytes_exact31": (
            vectors.shape[0] * 32 * 32 * 64 * 64 * 4
        ),
        "candidate": "16-bit H64 storage; widen to FP32 before current TF32x3 replay",
        "variants": variants,
        "selected": selected[0] if selected else None,
        "parent_checks": None,
        "parent_timing": None,
        "rotations": [],
    }
    if selected is not None:
        label, dtype = selected
        result["parent_checks"] = parent_checks(actual, dtype)
        result["parent_timing"] = strict_pairs(
            lambda: parent(actual),
            lambda: parent(actual, dtype),
            parent_pairs,
        )
        for global_seed in ROTATIONS:
            declared = _combine(DECLARED_SEED, global_seed)
            data = matrix_for(declared)
            row = {
                "global_seed": global_seed,
                "declared_seed": declared,
                "evaluator_seed": benchmark_input_seed(declared),
                "checks": parent_checks(data, dtype),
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
    parent_good = (
        result["parent_timing"] is not None
        and result["parent_timing"]["paired_improvement_fraction"] >= 0.005
        and result["parent_timing"]["candidate_faster_pairs"]
        >= 0.75 * parent_pairs
    )
    result["gate"] = {
        "stage_ge_8_percent": selected is not None,
        "parent_ge_half_percent": parent_good,
        "all_correctness": all_checks,
        "passed": bool(selected is not None and parent_good and all_checks),
    }
    result["decision"] = (
        "promote fp16 H64 workspace"
        if result["gate"]["passed"] and result["selected"] == "fp16"
        else "promote bf16 H64 workspace"
        if result["gate"]["passed"]
        else "close H64 workspace compression"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-pairs", type=int, default=24)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw542_e549_operator_half.json",
    )
    args = parser.parse_args()
    result = evaluate(args.stage_pairs, args.parent_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "variants": result["variants"],
                "selected": result["selected"],
                "parent_timing": result["parent_timing"],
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
