"""E1711: remove B32 producer's second reflector-norm reduction.

For alpha=-copysign(||x||,x0), the normalized Householder vector satisfies

    ||x-alpha*e0||^2 = 2*||x||*(||x||+abs(x0)).

Use that identity after the first unchanged FP32 norm reduction.  This keeps
the Householder algorithm and all update/replay structure intact while
removing one 64-value reduction from every spatial reflector block.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1670_b32_reader_scoped_acquire as base
from research.e1698_b32_pair8_masked_sparse_wy import masked_sparse_wy_builder


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1711_b32_analytic_reflector_norm.json"
NAME = "e1711_b32_analytic_reflector_norm"
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024
ORIGINAL_BUILD = sub._e549_build_band32_sparse_wy1024
ROTATIONS = (17, 5907, 99173, 20260703, 1, 3, 42, 1234, 7777, 31337, 99991, 20260706)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    old = '''            float norm2 = warp_sum(x0 * x0 + x1 * x1);
            float alpha = lane == 0
                ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
            alpha = __shfl_sync(0xffffffffu, alpha, 0);
            if (lane == 0) x0 -= alpha;
            norm2 = warp_sum(x0 * x0 + x1 * x1);
            float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                ? rsqrtf(norm2) : 0.0f;
            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'''
    new = '''            const float norm2 = warp_sum(x0 * x0 + x1 * x1);
            const float norm = lane == 0 ? sqrtf(norm2) : 0.0f;
            float alpha = lane == 0
                ? (x0 >= 0.0f ? -norm : norm) : 0.0f;
            const float reflector_norm2 = lane == 0
                ? 2.0f * norm * (norm + fabsf(x0)) : 0.0f;
            alpha = __shfl_sync(0xffffffffu, alpha, 0);
            if (lane == 0) x0 -= alpha;
            float inverse_norm = lane == 0 && reflector_norm2 > 1.0e-40f
                ? rsqrtf(reflector_norm2) : 0.0f;
            inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);'''
    count = source.count(old)
    if count != 2:
        raise RuntimeError(f"normalization anchor count {count}")
    return source.replace(old, new)


@functools.cache
def kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(candidate_source(), NAME), NAME
    )


def storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def chase(matrix, candidate=False):
    reflectors = storage(matrix)
    (kernel() if candidate else sub._e1208_b32_main_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (matrix, reflectors),
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles),
        (32, 8, 1),
        (matrix, matrix.shape[0]),
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (matrix, reflectors),
    )
    return matrix, reflectors


@contextmanager
def patched(candidate):
    # Deterministic padding is orthogonal to the arithmetic experiment and
    # prevents allocator contents from deciding the complete-parent result.
    sub._e549_build_band32_sparse_wy1024 = masked_sparse_wy_builder
    sub._e549_band32_to_tridiagonal_n1024 = (
        (lambda matrix: chase(matrix, True)) if candidate else ORIGINAL_CHASE
    )
    try:
        yield
    finally:
        sub._e549_build_band32_sparse_wy1024 = ORIGINAL_BUILD
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    band = base.assets.common_band()
    production_stage = chase(band.clone(), False)
    candidate_stage = chase(band.clone(), True)
    torch.cuda.synchronize()
    stage_difference = {
        "matrix_max_abs": float(
            (production_stage[0] - candidate_stage[0]).abs().amax()
        ),
        "reflectors_max_abs": float(
            (production_stage[1] - candidate_stage[1]).abs().amax()
        ),
        "matrix_finite": bool(torch.isfinite(candidate_stage[0]).all()),
        "reflectors_finite": bool(torch.isfinite(candidate_stage[1]).all()),
    }
    stage_ab = base.paired(
        lambda: chase(band.clone(), False),
        lambda: chase(band.clone(), True),
        pairs=48,
    )

    data = matrix_for()
    checks = {
        "production_mask": list(check_implementation(data, parent(data, False))),
        "candidate_mask": list(check_implementation(data, parent(data, True))),
    }
    parent_ab = None
    rotations = []
    if all(row[0] for row in checks.values()):
        parent_ab = base.paired(
            lambda: parent(data, False),
            lambda: parent(data, True),
            pairs=48,
        )
    if (
        parent_ab is not None
        and parent_ab["paired_saving_median_ms"] >= 0.05
    ):
        for rotation in ROTATIONS:
            local = matrix_for(rotation)
            rotations.append({
                "rotation": rotation,
                "checker": list(
                    check_implementation(local, parent(local, True))
                ),
            })
            print(json.dumps(rotations[-1]), flush=True)
    result = {
        "experiment": "E1711 B32 analytic reflector normalization",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "identity": "||x-alpha*e0||^2=2||x||(||x||+|x0|)",
        "stage_difference": stage_difference,
        "stage_ab": stage_ab,
        "checks": checks,
        "parent_ab": parent_ab,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.05
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
