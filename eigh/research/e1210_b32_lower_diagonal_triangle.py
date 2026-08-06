"""E1210: skip dead upper-half diagonal traffic in the lower-only B32 main."""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c35d159105590cc52f146925e1d69dfaf2388ad356838366dbd598230da41c76"
OUTPUT = ROOT / "results/e1210_b32_lower_diagonal_triangle.json"
NAME = "e1210_b32_lower_diagonal_triangle"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    copy = "                    if (row < length && lane < length) {"
    triangular_copy = (
        "                    if (row < length && lane < length "
        "&& lane <= row) {"
    )
    if text.count(copy) != 1:
        raise RuntimeError(f"diagonal copy anchor {text.count(copy)}")
    text = text.replace(copy, triangular_copy, 1)
    update = r'''                for (int j = lane; j < length; j += 32) {
                    const float w_j = 2.0f
                        * (right_projection[subgroup][j]
                           - vectors[block][j] * diagonal_scalar);
                    const float tile_value =
                        diagonal_tile[subgroup][row > j ? row : j][row > j ? j : row];
                    matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + support_start + j]
                        = tile_value
                        - (w_row * vectors[block][j] + u_row * w_j);
                }'''
    lower_update = r'''                for (int j = lane; j < length; j += 32) {
                    if (j <= row) {
                        const float w_j = 2.0f
                            * (right_projection[subgroup][j]
                               - vectors[block][j] * diagonal_scalar);
                        const float tile_value =
                            diagonal_tile[subgroup][row][j];
                        matrices[matrix_base
                            + (long long)(support_start + row) * n
                            + support_start + j]
                            = tile_value
                            - (w_row * vectors[block][j] + u_row * w_j);
                    }
                }'''
    if text.count(update) != 1:
        raise RuntimeError(f"diagonal update anchor {text.count(update)}")
    return text.replace(update, lower_update, 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    batch = matrix.shape[0]
    output = matrix.clone()
    reflectors = torch.empty(
        (batch, 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (batch, tiles, tiles), (32, 8, 1), (output, batch)
    )
    sub._e1208_b32_tail_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(value):
    sub._e549_band32_to_tridiagonal_n1024 = chase if value else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = harness.matrix_for()
    band = route.common_band(data)
    baseline = ORIGINAL(band)
    trial = chase(band)
    output = parent(data, True)
    result = {
        "experiment": "E1210 B32 lower-only diagonal triangle",
        "submission_sha256": EXPECTED,
        "checker": list(check_implementation(data, output)),
        "diagnostics": {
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
        },
    }
    result["stage_timing"] = harness.paired(
        lambda: ORIGINAL(band), lambda: chase(band), 32
    )
    result["parent_timing"] = harness.paired(
        lambda: parent(data, False), lambda: parent(data, True), 32
    )
    result["submission_sha256_at_finish"] = digest()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
