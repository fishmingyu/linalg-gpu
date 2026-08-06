"""BW460: fused identity assembly for shared fixed-rank complements.

Rankdef512 invokes Householder complements at (n,r)=(512,128), (384,192),
and (192,96); LAPACK-even512 invokes (256,128).  Production finishes each as

    E_tail - (E_head + frame) @ transform.

This research-only candidate preserves every normal-equation GEMM, owned
POTRF/TRSM, and checkpoint.  It computes ``frame @ transform`` and injects
the two identity contributions in one Triton output pass, avoiding a complete
n-by-n eye view and the n-by-r ``E_head + frame`` temporary.  No CQR
association is changed and ``submission.py`` is never edited.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from pathlib import Path
from typing import Any, Iterator

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
CASES = (
    ("rankdef512", 640, 512, 0, 770003, "rankdef"),
    ("lapack512", 640, 512, 0, 780001, "lapack_dense_even_spectrum"),
)
ROTATION_GLOBAL_SEEDS = (1, 5907, 99173, 20260703)
ORIGINAL_COMPLEMENT = sub._rankdef_householder_complement


PHASE_PROFILE = {
    "rankdef512": {
        "parent_median_ms": 31.995104,
        "inclusive_top3": [
            ["_rankdef_positive384_fast", 21.0759],
            ["_rankdef_positive384_root_split_one_sided", 11.7638],
            ["_rankdef_positive192_child_split_one_sided", 3.4268],
        ],
        "fixed_size_assets": {
            "three_complements_estimated_sum_ms": 3.4674,
            "three_cqr192_estimated_sum_ms": 5.5281,
            "n96_leaf_ms": 2.5262,
        },
    },
    "lapack512": {
        "parent_median_ms": 32.212578,
        "inclusive_top3": [
            ["lapack_even_manual", 28.7835],
            ["reuse_zero_root_split", 11.7197],
            ["_lapack_even_child_one_sided256", 7.9295],
        ],
        "fixed_size_assets": {
            "main_n128_leaf_ms": 4.39,
            "three_child_cqr128_estimated_sum_ms": 3.0249,
            "one_complement_ms": 1.2347,
        },
    },
    "shared_top3": [
        "owned n128 POTRF/TRSM CQR asset",
        "fixed-rank Householder complement",
        "final residual certification",
    ],
}


@triton.jit
def _assemble_complement_kernel(
    product,
    transform,
    output,
    total,
    n: tl.constexpr,
    rank: tl.constexpr,
    complement: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < total
    matrix = offsets // (n * complement)
    element = offsets - matrix * n * complement
    row = element // complement
    column = element - row * complement
    value = -tl.load(product + offsets, mask=mask, other=0.0)
    head = tl.load(
        transform + matrix * rank * complement + row * complement + column,
        mask=mask & (row < rank),
        other=0.0,
    )
    value -= head
    value += (row == rank + column).to(tl.float32)
    tl.store(output + offsets, value, mask=mask)


@torch.no_grad()
def assemble(frame: torch.Tensor, transform: torch.Tensor) -> torch.Tensor:
    batch, n, rank = frame.shape
    complement = n - rank
    product = frame @ transform
    output = torch.empty(
        (batch, n, complement), device=frame.device, dtype=frame.dtype
    )
    total = output.numel()
    _assemble_complement_kernel[(triton.cdiv(total, 4096),)](
        product,
        transform,
        output,
        total,
        n=n,
        rank=rank,
        complement=complement,
        BLOCK=4096,
        num_warps=8,
        num_stages=1,
    )
    return output


@torch.no_grad()
def candidate_complement(frame: torch.Tensor) -> torch.Tensor:
    batch, n, rank = frame.shape
    if rank not in (96, 128, 192):
        return ORIGINAL_COMPLEMENT(frame)
    eye_rank = torch.eye(
        rank, device=frame.device, dtype=frame.dtype
    ).expand(batch, -1, -1)
    top = frame[:, :rank, :]
    bottom = frame[:, rank:, :]
    system = eye_rank + top.mT
    right_hand_side = bottom.mT
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        normal = system.mT @ system
        normal_rhs = system.mT @ right_hand_side
        lower = torch.empty_like(normal)
        if rank == 96:
            sub._rankdef_potrf96_kernel().launch(
                (batch, 1, 1),
                (128, 1, 1),
                (normal, lower, batch, 0.0),
                shared_mem=(sub._RANKDEF_N96_TRI + 1) * 4,
            )
            inverse_transpose = sub._rankdef_right_solve96(
                eye_rank.clone(), lower
            )
        elif rank == 128:
            sub._e095_potrf128_kernel().launch(
                (batch, 1, 1),
                (128, 1, 1),
                (normal, lower, batch, 0.0),
                shared_mem=(sub._E095_N128_TRI + 1) * 4,
            )
            inverse_transpose = sub._rankdef_right_solve128(
                eye_rank.clone(), lower
            )
        else:
            sub._rankdef_potrf192_kernel().launch(
                (batch, 1, 1),
                (256, 1, 1),
                (normal, lower, batch, 0.0),
                shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
            )
            inverse_transpose = sub._rankdef_right_solve192(
                eye_rank.clone(), lower
            )
        transform = inverse_transpose @ (
            inverse_transpose.mT @ normal_rhs
        )
        return assemble(frame, transform)
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(coverage: dict[str, int] | None = None) -> Iterator[None]:
    original = sub._rankdef_householder_complement

    def replacement(frame: torch.Tensor):
        if coverage is not None:
            label = "x".join(str(v) for v in frame.shape)
            coverage[label] = coverage.get(label, 0) + 1
        return candidate_complement(frame)

    sub._rankdef_householder_complement = replacement
    try:
        yield
    finally:
        sub._rankdef_householder_complement = original


def matrix_for(spec, declared_seed: int | None = None):
    _, batch, n, cond, seed, case = spec
    selected = seed if declared_seed is None else declared_seed
    return generate_input(batch, n, cond, benchmark_input_seed(selected), case)


@torch.no_grad()
def parent_call(
    matrix: torch.Tensor,
    candidate: bool,
    coverage: dict[str, int] | None = None,
):
    if not candidate:
        return sub.custom_kernel(matrix)
    with patched(coverage):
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
def capture_frames(matrix: torch.Tensor):
    captures = []
    original = sub._rankdef_householder_complement

    def wrapper(frame: torch.Tensor):
        captures.append(frame.clone())
        return original(frame)

    sub._rankdef_householder_complement = wrapper
    try:
        sub.custom_kernel(matrix)
        torch.cuda.synchronize()
    finally:
        sub._rankdef_householder_complement = original
    return captures


@torch.no_grad()
def check_parent(matrix: torch.Tensor) -> dict[str, Any]:
    coverage: dict[str, int] = {}
    try:
        output = parent_call(matrix, True, coverage)
        good, message = check_implementation(matrix, output)
        return {
            "passed": bool(good),
            "message": message,
            "coverage": coverage,
            "error": None,
        }
    except Exception as error:
        return {
            "passed": False,
            "message": "candidate raised",
            "coverage": coverage,
            "error": repr(error),
        }


@torch.no_grad()
def evaluate(pairs: int, isolated_pairs: int) -> dict[str, Any]:
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("BW460 requires the default CUDA stream")
    result: dict[str, Any] = {
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "phase_profile": PHASE_PROFILE,
        "candidate": "fused_fixed_rank_complement_identity_assembly",
        "cases": {},
        "rotations": {},
        "submission_modified": False,
    }
    for spec in CASES:
        label = spec[0]
        matrix = matrix_for(spec)
        frames = capture_frames(matrix)
        isolated = []
        for frame in frames:
            production = ORIGINAL_COMPLEMENT(frame)
            candidate = candidate_complement(frame)
            torch.cuda.synchronize()
            isolated.append(
                {
                    "shape": list(frame.shape),
                    "max_abs_diff": float(
                        (candidate - production).abs().amax().item()
                    ),
                    "timing": paired(
                        lambda frame=frame: ORIGINAL_COMPLEMENT(frame),
                        lambda frame=frame: candidate_complement(frame),
                        isolated_pairs,
                    ),
                }
            )
            del production, candidate
        checker = check_parent(matrix)
        timing = paired(
            lambda matrix=matrix: parent_call(matrix, False),
            lambda matrix=matrix: parent_call(matrix, True),
            pairs,
        )
        result["cases"][label] = {
            "checker": checker,
            "isolated": isolated,
            "parent_timing": timing,
        }
        print(label, checker, timing, flush=True)
        del frames, matrix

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
        result["rotations"][label] = rows

    checks_good = all(
        row["checker"]["passed"] for row in result["cases"].values()
    ) and all(
        rotation["checker"]["passed"]
        for rows in result["rotations"].values()
        for rotation in rows
    )
    parent_gains = [
        row["parent_timing"]["speedup"] for row in result["cases"].values()
    ]
    result["decision"] = (
        "promote for integration audit"
        if checks_good and max(parent_gains) >= 1.005 and min(parent_gains) >= 0.998
        else "close: checker, half-percent gain, or cross-parent regression gate failed"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=13)
    parser.add_argument("--isolated-pairs", type=int, default=9)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "bw460_complement_identity_assembly.json",
    )
    args = parser.parse_args()
    result = evaluate(args.pairs, args.isolated_pairs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"decision": result["decision"], "cases": {key: value["parent_timing"] for key, value in result["cases"].items()}}, indent=2))
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
