"""BW461: keep shared n128 Cholesky factors packed end-to-end.

The owned n128 POTRF already computes in packed shared memory, then expands
8256 useful lower-triangle values into a 16384-element dense tensor.  Every
consumer reads only the lower triangle.  This research-only candidate stores
the packed factor directly and switches the otherwise arithmetic-identical
n128 panel TRSM to packed addresses.  Panel order, FMAs, checkpoint schedule,
thresholds, and all high-level tensor associations are unchanged.
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import json
import statistics
from pathlib import Path
from typing import Any, Iterator

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
RANKDEF_SPEC = ("rankdef512", 640, 512, 0, 770003, "rankdef")
LAPACK_SPEC = (
    "lapack512", 640, 512, 0, 780001, "lapack_dense_even_spectrum"
)
CASES = (RANKDEF_SPEC, LAPACK_SPEC)
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)
POTRF_NAME = "bw461_potrf128_packed_output_p16"
TRSM_NAME = "bw461_right_trsm128_packed_p32"


def packed_potrf_source() -> str:
    source = (
        sub._N160_PACKED_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 128;")
        .replace("potrf160_packed_shared_full_output", POTRF_NAME)
        .replace("right_trsm160_packed_block16_rows32", "bw461_unused_trsm_p16")
    )
    old = '''  float* destination = packed_lower + (long long)matrix_id * NN;
  for (int index = tid; index < NN; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;
  }
}'''
    new = '''  float* destination = packed_lower + (long long)matrix_id * TRI;
  for (int index = tid; index < TRI; index += blockDim.x)
    destination[index] = factor[index];
}'''
    if source.count(old) != 1:
        raise RuntimeError("n128 POTRF dense-output template changed")
    return source.replace(old, new, 1)


def packed_trsm_source() -> str:
    return (
        sub._N160_PACKED_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 128;")
        .replace("constexpr int PANEL = 16;", "constexpr int PANEL = 32;")
        .replace("potrf160_packed_shared_full_output", "bw461_unused_potrf_p32")
        .replace("right_trsm160_packed_block16_rows32", TRSM_NAME)
    )


@functools.cache
def packed_potrf_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(packed_potrf_source(), POTRF_NAME), POTRF_NAME
    )


@functools.cache
def packed_trsm_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(packed_trsm_source(), TRSM_NAME), TRSM_NAME
    )


@contextlib.contextmanager
def patched() -> Iterator[None]:
    original_potrf = sub._e095_potrf128_kernel
    original_trsm = sub._e095_trsm128_kernel
    sub._e095_potrf128_kernel = packed_potrf_kernel
    sub._e095_trsm128_kernel = packed_trsm_kernel
    try:
        yield
    finally:
        sub._e095_potrf128_kernel = original_potrf
        sub._e095_trsm128_kernel = original_trsm


def matrix_for(spec, declared_seed: int | None = None):
    _, batch, n, cond, seed, case = spec
    selected = seed if declared_seed is None else declared_seed
    return generate_input(batch, n, cond, benchmark_input_seed(selected), case)


@torch.no_grad()
def parent_call(matrix: torch.Tensor, candidate: bool):
    if not candidate:
        return sub.custom_kernel(matrix)
    with patched():
        return sub.custom_kernel(matrix)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = begin.elapsed_time(end)
    del output
    return duration


@torch.no_grad()
def paired(baseline, candidate, pairs: int) -> dict[str, Any]:
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", baseline), ("candidate", candidate))
        if pair % 2:
            order = tuple(reversed(order))
        local = {}
        for name, function in order:
            sample = elapsed(function)
            samples[name].append(sample)
            local[name] = sample
        deltas.append(local["candidate"] - local["production"])
    production = statistics.median(samples["production"])
    candidate_time = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": candidate_time,
        "speedup": production / candidate_time,
        "reduction_percent": 100.0 * (1.0 - candidate_time / production),
        "median_paired_delta_ms": statistics.median(deltas),
        "faster_pairs": sum(delta < 0.0 for delta in deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@torch.no_grad()
def capture_stage_calls(matrix: torch.Tensor, label: str):
    calls: list[tuple[torch.Tensor, dict[str, Any]]] = []
    if label == "rankdef512":
        name = "_rankdef_cqr128"
    else:
        name = "_lapack_child_cqr128"
    original = getattr(sub, name)

    def wrapper(value: torch.Tensor, **kwargs):
        calls.append((value.clone(), dict(kwargs)))
        return original(value, **kwargs)

    setattr(sub, name, wrapper)
    try:
        sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        setattr(sub, name, original)
    return original, calls


@torch.no_grad()
def stage_group(original, calls, candidate: bool):
    def execute():
        outputs = []
        for matrix, kwargs in calls:
            outputs.append(original(matrix, **kwargs))
        return outputs

    if not candidate:
        return execute()
    with patched():
        return execute()


@torch.no_grad()
def check_parent(matrix: torch.Tensor) -> dict[str, Any]:
    try:
        output = parent_call(matrix, True)
        good, message = check_implementation(matrix, output)
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        return {"passed": False, "message": "candidate raised", "error": repr(error)}


@torch.no_grad()
def evaluate(stage_pairs: int, parent_pairs: int) -> dict[str, Any]:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW461 requires the default CUDA stream")
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "packed_n128_factor_storage_and_addresses",
        "stage_gate": {},
        "parents": None,
        "rotations": None,
        "submission_modified": False,
    }
    matrices = {}
    gate_good = True
    for spec in CASES:
        label = spec[0]
        matrix = matrix_for(spec)
        matrices[label] = matrix
        original, calls = capture_stage_calls(matrix, label)
        production = stage_group(original, calls, False)
        candidate = stage_group(original, calls, True)
        torch.cuda.synchronize()
        differences = [
            float((new - old).abs().amax().item())
            for old, new in zip(production, candidate)
        ]
        timing = paired(
            lambda original=original, calls=calls: stage_group(original, calls, False),
            lambda original=original, calls=calls: stage_group(original, calls, True),
            stage_pairs,
        )
        result["stage_gate"][label] = {
            "calls": len(calls),
            "shapes": [list(call[0].shape) for call in calls],
            "max_abs_differences": differences,
            "timing": timing,
        }
        gate_good = gate_good and timing["speedup"] >= 1.005
        print("stage", label, timing, differences, flush=True)
        del production, candidate, calls

    if not gate_good:
        result["decision"] = "close: isolated shared stages did not both clear 0.5%"
        return result

    parents = {}
    for spec in CASES:
        label = spec[0]
        matrix = matrices[label]
        parents[label] = {
            "checker": check_parent(matrix),
            "timing": paired(
                lambda matrix=matrix: parent_call(matrix, False),
                lambda matrix=matrix: parent_call(matrix, True),
                parent_pairs,
            ),
        }
        print("parent", label, parents[label], flush=True)
    result["parents"] = parents

    rotations = {}
    for spec in CASES:
        label = spec[0]
        rows = []
        for global_seed in ROTATION_GLOBAL_SEEDS:
            declared = _combine(spec[4], global_seed)
            matrix = matrix_for(spec, declared)
            checked = check_parent(matrix)
            rows.append(
                {
                    "global_seed": global_seed,
                    "declared_seed": declared,
                    "actual_seed": benchmark_input_seed(declared),
                    "checker": checked,
                }
            )
            print("rotation", label, global_seed, checked["passed"], flush=True)
            del matrix
        rotations[label] = rows
    result["rotations"] = rotations
    checks_good = all(row["checker"]["passed"] for row in parents.values())
    checks_good = checks_good and all(
        row["checker"]["passed"]
        for rows in rotations.values()
        for row in rows
    )
    gains = [row["timing"]["speedup"] for row in parents.values()]
    result["decision"] = (
        "promote for integration audit"
        if checks_good and max(gains) >= 1.005 and min(gains) >= 0.998
        else "close: correctness, parent gain, or cross-parent regression gate failed"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-pairs", type=int, default=15)
    parser.add_argument("--parent-pairs", type=int, default=25)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw461_n128_packed_factor.json",
    )
    args = parser.parse_args()
    if args.parent_pairs < 20:
        raise ValueError("BW461 requires at least twenty parent pairs")
    result = evaluate(args.stage_pairs, args.parent_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "stage_gate": result["stage_gate"], "parents": result["parents"]}, indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
