"""E1124: compute one B32 cross update and transpose through shared memory."""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e1068_b32_diamond_frontier as source_tools
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "228c02f0b00c4676a0ce806055a0b001f0b5761fe5413b1ff89b80dd9b3006a5"
OUTPUT = ROOT / "results/e1124_b32_single_cross_compute.json"
NAME = "e1124_b32_single_cross_compute"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source, old_name = source_tools.production_source()
    source = source.replace(old_name, NAME, 1).replace(
        "__shared__ float upper_tile[4][32][32];",
        "__shared__ float upper_tile[4][32][33];",
        1,
    )
    lower_copy = r'''                    if (row < prefetch_next_length && lane < length) {
                        const int dst = __cvta_generic_to_shared(
                            &lower_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(prefetch_next_start + row) * n
                            + support_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
'''
    if source.count(lower_copy) != 1:
        raise RuntimeError(f"lower copy anchor: {source.count(lower_copy)}")
    source = source.replace(lower_copy, "", 1)
    if source.count("lower_tile[subgroup][row][j]") != 2:
        raise RuntimeError("lower tile consumer count changed")
    source = source.replace(
        "lower_tile[subgroup][row][j]",
        "upper_tile[subgroup][j][row]",
    )
    upper_store = r'''                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] = updated;
'''
    staged_store = upper_store + r'''                    upper_tile[subgroup][row][j] = updated;
'''
    if source.count(upper_store) != 1:
        raise RuntimeError(f"upper store anchor: {source.count(upper_store)}")
    source = source.replace(upper_store, staged_store, 1)
    lower_loop = r'''            for (int row = local_warp; row < next_length; row += local_warps) {
                for (int j = lane; j < length; j += 32) {
                    const float updated =
                        upper_tile[subgroup][j][row]
                        - 2.0f * left_projection[subgroup][row] * vectors[block][j]
                        - 2.0f * vectors[block + 1][row] * right_projection[subgroup][j]
                        + 4.0f * vectors[block + 1][row] * cross_scalar
                            * vectors[block][j];
                    matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j] = updated;
                }
            }
'''
    copy_loop = r'''            __syncthreads();
            for (int row = local_warp; row < next_length; row += local_warps) {
                for (int j = lane; j < length; j += 32) {
                    matrices[matrix_base
                        + (long long)(next_start + row) * n
                        + support_start + j]
                        = upper_tile[subgroup][j][row];
                }
            }
'''
    if source.count(lower_loop) != 1:
        raise RuntimeError(f"lower loop anchor: {source.count(lower_loop)}")
    return source.replace(lower_loop, copy_loop, 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, enabled):
    with patched(enabled):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    trial = chase(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "reflectors_nonfinite": int((~torch.isfinite(trial[1])).sum()),
    }
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    del output
    parent_timing = None
    if checker[0] and stage["paired_saving_median_ms"] >= 0.10:
        parent_timing = harness.paired(
            lambda: parent(matrix, False),
            lambda: parent(matrix, True),
            20,
        )
    result = {
        "experiment": "E1124 B32 single cross compute",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "stage_timing": stage,
        "parent_checker": checker,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
