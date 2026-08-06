"""Audit E599--E602 step40 and test a fixed-shape split4 n1024 solve.

Research-only monkey patches; ``submission.py`` is never edited.  Official
actual and rotation seeds use evaluator semantics (declared seed 770002).
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
FROZEN_HASH = "0a181f419ce4a5dccd4f4cab078045d9a0d31d71a6b8dfcbef27f6f31ee93dfb"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL = sub._e549_tridiag_solve1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(combined_seed: int | None = None) -> torch.Tensor:
    seed = (
        benchmark_input_seed(DECLARED_SEED)
        if combined_seed is None
        else combined_seed
    )
    return generate_input(60, 1024, 2, seed, "mixed")


def exact_mask(data: torch.Tensor) -> torch.Tensor:
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


def base_source(name: str, steps: int, threads: int = 1024) -> str:
    return (
        sub._TRIDIAG_TWISTED512_SOURCE
        .replace("constexpr int N = 512;", "constexpr int N = 1024;")
        .replace("__launch_bounds__(512, 1)", f"__launch_bounds__({threads}, 1)")
        .replace(
            "for (int step = 0; step < 30; ++step)",
            f"for (int step = 0; step < {steps}; ++step)",
        )
        .replace("tridiag_twisted512", name)
    )


@functools.cache
def step_kernel(steps: int):
    name = f"bw483_tridiag1024_step{steps}"
    return sub.CUDAKernel(sub._fast_nvrtc_compile(base_source(name, steps), name), name)


@functools.cache
def bisection_only_kernel(steps: int):
    name = f"bw483_tridiag1024_bisection_only_step{steps}"
    source = base_source(name, steps)
    marker = "    values[(long long)batch * N + eigen] = lambda;\n\n    // Forward"
    replacement = (
        "    values[(long long)batch * N + eigen] = lambda;\n"
        "    return;\n\n    // Forward"
    )
    if source.count(marker) != 1:
        raise RuntimeError("bisection-only source template changed")
    source = source.replace(marker, replacement, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.cache
def split4_kernel():
    name = "bw483_tridiag1024_step42_split4"
    source = base_source(name, 42, threads=256)
    old = '''    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();

    if (eigen == 0) {'''
    new = '''    constexpr int SHARDS = 4;
    constexpr int EIGEN_PER_SHARD = 256;
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {'''
    if source.count(old) != 1:
        raise RuntimeError("split4 source template changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def launch(matrix: torch.Tensor, mode: str):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    if mode == "production":
        return ORIGINAL(matrix)
    if mode == "step40":
        step_kernel(40).launch(
            (batch, 1, 1), (1024, 1, 1),
            (matrix, vectors, values, workspace),
        )
    elif mode == "bisection42":
        bisection_only_kernel(42).launch(
            (batch, 1, 1), (1024, 1, 1),
            (matrix, vectors, values, workspace),
        )
    elif mode == "split4":
        split4_kernel().launch(
            (batch * 4, 1, 1), (256, 1, 1),
            (matrix, vectors, values, workspace),
        )
    else:
        raise ValueError(mode)
    return vectors, values


@contextmanager
def patched(mode: str):
    if mode == "production":
        replacement = ORIGINAL
    else:
        replacement = lambda matrix: launch(matrix, mode)
    sub._e549_tridiag_solve1024 = replacement
    try:
        yield
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, mode: str):
    with patched(mode):
        return sub.custom_kernel(data)


@torch.no_grad()
def exact_core(data: torch.Tensor, mode: str):
    exact = data[exact_mask(data)].contiguous()
    with patched(mode):
        output = sub._e549_owned_exact1024(exact)
    return exact, output


def elapsed(function):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def paired(functions: dict[str, object], pairs: int) -> dict:
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for pair in range(pairs):
        order = (
            ("production", "candidate")
            if pair % 2 == 0
            else ("candidate", "production")
        )
        local = {}
        for name in order:
            clear_l2_cache()
            value, output = elapsed(functions[name])
            samples[name].append(value)
            local[name] = value
            del output
        savings.append(local["production"] - local["candidate"])
    production = statistics.median(samples["production"])
    candidate = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production,
        "candidate_median_ms": candidate,
        "independent_reduction_fraction": 1.0 - candidate / production,
        "paired_saving_median_ms": statistics.median(savings),
        "paired_reduction_fraction": statistics.median(savings) / production,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def capture_tridiagonal(data: torch.Tensor) -> torch.Tensor:
    captured = []

    def wrapper(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    sub._e549_tridiag_solve1024 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one tridiagonal call, got {len(captured)}")
    return captured[0]


def difference(production, candidate) -> dict:
    return {
        "vectors_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "values_max_abs": float((production[1] - candidate[1]).abs().amax()),
        "vectors_bitwise_equal": bool(torch.equal(production[0], candidate[0])),
        "values_bitwise_equal": bool(torch.equal(production[1], candidate[1])),
    }


@torch.no_grad()
def case_audit(label: str, data: torch.Tensor, mode: str) -> dict:
    exact, exact_output = exact_core(data, mode)
    parent_output = parent(data, mode)
    exact_check = check_implementation(exact, exact_output)
    parent_check = check_implementation(data, parent_output)
    return {
        "label": label,
        "combined_seed_exact_batch": exact.shape[0],
        "exact_checker": [bool(exact_check[0]), exact_check[1]],
        "parent_checker": [bool(parent_check[0]), parent_check[1]],
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-pairs", type=int, default=24)
    parser.add_argument("--parent-pairs", type=int, default=32)
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "results" / "bw483_tridiag40_split4_audit.json",
    )
    args = parser.parse_args()
    before = source_hash()
    if before != FROZEN_HASH:
        raise RuntimeError(f"source drift: expected {FROZEN_HASH}, got {before}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW483 requires default CUDA stream")

    actual = matrix_for()
    tridiagonal = capture_tridiagonal(actual)
    result = {
        "experiment": "BW483 tridiag step40 and split4 audit",
        "submission_sha256_before": before,
        "device": {
            "logical_index": torch.cuda.current_device(),
            "name": torch.cuda.get_device_name(),
            "uuid": str(torch.cuda.get_device_properties(0).uuid),
            "current_stream": current,
            "default_stream": default,
        },
        "seed_semantics": {
            "declared_seed": DECLARED_SEED,
            "actual_evaluator_seed": benchmark_input_seed(DECLARED_SEED),
            "rotation_global_seeds": list(ROTATIONS),
        },
        "prior_art_audit": {
            "e599": "source-only sweep; no retained result and no source-hash guard",
            "e600_step36": "actual passed but only 6/12 fuzz seeds; reject correctness",
            "e601_step40": "40/40 direct fuzz seeds passed exact-core checker",
            "e602_step40": (
                "result-only, no reproducible script; 32-pair median saving "
                "0.2002 ms, 22/32 wins, 0.2785% of its 71.8788 ms parent"
            ),
        },
        "tridiagonal_shape": list(tridiagonal.shape),
    }

    print("step40 stage", flush=True)
    result["step40_stage"] = paired(
        {
            "production": lambda: launch(tridiagonal, "production"),
            "candidate": lambda: launch(tridiagonal, "step40"),
        },
        args.stage_pairs,
    )
    step_cases = [("actual", actual)] + [
        (f"rotation_{seed}", matrix_for(_combine(DECLARED_SEED, seed)))
        for seed in ROTATIONS
    ]
    result["step40_case_audit"] = []
    for label, data in step_cases:
        print("step40 audit", label, flush=True)
        result["step40_case_audit"].append(case_audit(label, data, "step40"))
    print("step40 parent32", flush=True)
    result["step40_parent_32_pair"] = paired(
        {
            "production": lambda: parent(actual, "production"),
            "candidate": lambda: parent(actual, "step40"),
        },
        args.parent_pairs,
    )
    step_guard = all(
        row["exact_checker"][0] and row["parent_checker"][0]
        for row in result["step40_case_audit"]
    )
    step_parent = result["step40_parent_32_pair"]
    step_gate = (
        step_guard
        and step_parent["paired_reduction_fraction"] >= 0.005
        and step_parent["candidate_faster_pairs"] >= 24
    )
    result["step40_gate"] = {
        "guard": step_guard,
        "parent_ge_half_percent": step_parent["paired_reduction_fraction"] >= 0.005,
        "wins_ge_24_of_32": step_parent["candidate_faster_pairs"] >= 24,
        "passed": step_gate,
    }

    print("internal profile", flush=True)
    result["bisection42_stage"] = paired(
        {
            "production": lambda: launch(tridiagonal, "production"),
            "candidate": lambda: launch(tridiagonal, "bisection42"),
        },
        args.stage_pairs,
    )
    total = result["bisection42_stage"]["production_median_ms"]
    bisection = result["bisection42_stage"]["candidate_median_ms"]
    result["internal_attribution"] = {
        "total_solve_ms": total,
        "bisection_and_bounds_ms": bisection,
        "inverse_iteration_twist_normalize_ms": total - bisection,
        "bisection_fraction": bisection / total,
        "inverse_fraction": (total - bisection) / total,
    }

    print("split4 stage", flush=True)
    result["split4_stage"] = paired(
        {
            "production": lambda: launch(tridiagonal, "production"),
            "candidate": lambda: launch(tridiagonal, "split4"),
        },
        args.stage_pairs,
    )
    production_output = launch(tridiagonal, "production")
    split_output = launch(tridiagonal, "split4")
    result["split4_numerical"] = difference(production_output, split_output)
    required_parent = step_parent["production_median_ms"] * 0.005
    result["split4_required_parent_saving_ms"] = required_parent
    split_stage_gate = (
        result["split4_stage"]["paired_saving_median_ms"] >= required_parent
        and result["split4_stage"]["candidate_faster_pairs"] >= 18
        and result["split4_numerical"]["vectors_bitwise_equal"]
        and result["split4_numerical"]["values_bitwise_equal"]
    )
    result["split4_stage_gate"] = split_stage_gate
    result["split4_case_audit"] = []
    result["split4_parent_32_pair"] = None
    if split_stage_gate:
        for label, data in step_cases:
            print("split4 audit", label, flush=True)
            result["split4_case_audit"].append(case_audit(label, data, "split4"))
        split_guard = all(
            row["exact_checker"][0] and row["parent_checker"][0]
            for row in result["split4_case_audit"]
        )
        result["split4_guard_gate"] = split_guard
        if split_guard:
            print("split4 parent32", flush=True)
            result["split4_parent_32_pair"] = paired(
                {
                    "production": lambda: parent(actual, "production"),
                    "candidate": lambda: parent(actual, "split4"),
                },
                args.parent_pairs,
            )
    else:
        result["split4_guard_gate"] = None

    split_parent = result["split4_parent_32_pair"]
    split_gate = bool(
        split_parent
        and result.get("split4_guard_gate")
        and split_parent["paired_reduction_fraction"] >= 0.005
        and split_parent["candidate_faster_pairs"] >= 24
    )
    if step_gate:
        decision = "PROMOTE_STEP40"
    elif split_gate:
        decision = "PROMOTE_SPLIT4"
    else:
        decision = "REJECT_STEP40_AND_SPLIT4"
    result["decision"] = decision
    after = source_hash()
    result["submission_sha256_after"] = after
    result["submission_modified"] = before != after
    if before != after:
        raise RuntimeError(f"submission changed: {before} -> {after}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "step40_stage": {
            key: value for key, value in result["step40_stage"].items()
            if key not in ("samples_ms", "paired_savings_ms")
        },
        "step40_parent": {
            key: value for key, value in step_parent.items()
            if key not in ("samples_ms", "paired_savings_ms")
        },
        "step40_gate": result["step40_gate"],
        "internal": result["internal_attribution"],
        "split4_stage": {
            key: value for key, value in result["split4_stage"].items()
            if key not in ("samples_ms", "paired_savings_ms")
        },
        "split4_stage_gate": split_stage_gate,
        "split4_parent": None if split_parent is None else {
            key: value for key, value in split_parent.items()
            if key not in ("samples_ms", "paired_savings_ms")
        },
        "decision": decision,
        "hash": after,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
