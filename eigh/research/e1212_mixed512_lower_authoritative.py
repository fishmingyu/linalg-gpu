"""E1212: make the n512 cluster8 bulge chase lower-triangle authoritative."""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c35d159105590cc52f146925e1d69dfaf2388ad356838366dbd598230da41c76"
OUTPUT = ROOT / "results/e1212_mixed512_lower_authoritative.json"
NAME = "e1212_n512_lower_authoritative"
ORIGINAL = sub._e214_band32_to_tridiagonal_n512


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = sub._e214_n512_cluster8_source().replace(
        sub._E214_N512_CLUSTER8_NAME, NAME, 1
    )
    text = text.replace(
        "    __shared__ float diagonal_tile[2][32][32];",
        "    __shared__ float diagonal_tile[2][32][33];",
        1,
    ).replace(
        "    __shared__ float lower_tile[2][32][32];",
        "    __shared__ float lower_tile[2][32][33];",
        1,
    ).replace(
        "    __shared__ float upper_tile[2][32][32];\n", "", 1
    )
    upper_copy = r'''                    if (row < length && lane < prefetch_next_length) {
                        const int dst = __cvta_generic_to_shared(
                            &upper_tile[subgroup][row][lane]);
                        const float* src = matrices + matrix_base
                            + (long long)(support_start + row) * n
                            + prefetch_next_start + lane;
                        asm volatile(
                            "cp.async.ca.shared.global [%0], [%1], 4;"
                            :: "r"(dst), "l"(src));
                    }
'''
    if text.count(upper_copy) != 1:
        raise RuntimeError("upper copy anchor changed")
    text = text.replace(upper_copy, "", 1)
    first_wait = r'''            if (block + 1 < block_count)
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            else
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();

            // Diagonal tile H_k A_kk H_k.'''
    first_publish = first_wait.replace(
        "            __syncwarp();", "            __syncthreads();"
    )
    if text.count(first_wait) != 1:
        raise RuntimeError("diagonal publish anchor changed")
    text = text.replace(first_wait, first_publish, 1)
    cross_wait = r'''            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();

            // Both projections of the neighboring off-diagonal tile.'''
    cross_publish = cross_wait.replace(
        "            __syncwarp();", "            __syncthreads();"
    )
    if text.count(cross_wait) != 1:
        raise RuntimeError("cross publish anchor changed")
    text = text.replace(cross_wait, cross_publish, 1)
    diagonal = "diagonal_tile[subgroup][row][j]"
    if text.count(diagonal) != 2:
        raise RuntimeError("diagonal access count changed")
    text = text.replace(
        diagonal,
        "diagonal_tile[subgroup][row > j ? row : j][row > j ? j : row]",
    )
    prefix = r'''            for (int j = lane; j < first_length; j += 32) {
                dot += matrices[matrix_base + (long long)prefix_row * n
                                + first_support + j] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const float updated = matrices[
                    matrix_base + (long long)prefix_row * n
                    + first_support + j] - 2.0f * dot * vectors[0][j];
                matrices[matrix_base + (long long)prefix_row * n
                         + first_support + j] = updated;
                matrices[matrix_base + (long long)(first_support + j) * n
                         + prefix_row] = updated;
            }'''
    lower_prefix = r'''            for (int j = lane; j < first_length; j += 32) {
                dot += matrices[matrix_base
                                + (long long)(first_support + j) * n
                                + prefix_row] * vectors[0][j];
            }
            dot = warp_sum(dot);
            dot = __shfl_sync(0xffffffffu, dot, 0);
            for (int j = lane; j < first_length; j += 32) {
                const long long lower = matrix_base
                    + (long long)(first_support + j) * n + prefix_row;
                matrices[lower] -= 2.0f * dot * vectors[0][j];
            }'''
    if text.count(prefix) != 1:
        raise RuntimeError("prefix anchor changed")
    text = text.replace(prefix, lower_prefix, 1)
    if text.count("upper_tile[subgroup][row][j]") != 2:
        raise RuntimeError("upper access count changed")
    text = text.replace(
        "upper_tile[subgroup][row][j]",
        "lower_tile[subgroup][j][row]",
        1,
    )
    upper_update = r'''            for (int row = local_warp; row < length; row += local_warps) {
                for (int j = lane; j < next_length; j += 32) {
                    const float updated = upper_tile[subgroup][row][j]
                        - 2.0f * vectors[block][row] * left_projection[subgroup][j]
                        - 2.0f * right_projection[subgroup][row] * vectors[block + 1][j]
                        + 4.0f * vectors[block][row] * cross_scalar
                            * vectors[block + 1][j];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + next_start + j] = updated;
                }
            }
'''
    if text.count(upper_update) != 1:
        raise RuntimeError("upper update anchor changed")
    text = text.replace(upper_update, "", 1)
    tail_upper = r'''                            matrices[matrix_base
                                + (long long)(support_start + j) * n
                                + tail_start] = updated;
'''
    if text.count(tail_upper) != 1:
        raise RuntimeError("tail upper store anchor changed")
    text = text.replace(tail_upper, "", 1)
    if "upper_tile" in text:
        raise RuntimeError("upper tile remains live")
    return text


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(value):
    sub._e214_band32_to_tridiagonal_n512 = chase if value else ORIGINAL
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL


def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_band(data):
    captured = []

    def wrapper(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    sub._e214_band32_to_tridiagonal_n512 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(len(captured))
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = capture_band(data)
    baseline = ORIGINAL(band)
    trial = chase(band)
    output = parent(data, True)
    checker = list(check_implementation(data, output))
    diagnostics = {
        "band_shape": list(band.shape),
        "diagonal_max_abs": float(
            (
                baseline[0].diagonal(dim1=-2, dim2=-1)
                - trial[0].diagonal(dim1=-2, dim2=-1)
            ).abs().amax()
        ),
        "subdiagonal_max_abs": float(
            (
                torch.diagonal(baseline[0], offset=-1, dim1=-2, dim2=-1)
                - torch.diagonal(trial[0], offset=-1, dim1=-2, dim2=-1)
            ).abs().amax()
        ),
        "reflector_max_abs": float((baseline[1] - trial[1]).abs().amax()),
    }
    stage = paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    parent_timing = None
    if checker[0] and stage["paired_saving_median_ms"] >= 0.10:
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 32
        )
    result = {
        "experiment": "E1212 mixed512 lower-authoritative B32",
        "submission_sha256": EXPECTED,
        "checker": checker,
        "diagnostics": diagnostics,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
