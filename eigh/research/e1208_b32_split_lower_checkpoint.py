"""E1208: split lower-only B32 main and production tail at a fast mirror grid."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e929_mixed1024_wavefront_b32 as route
from research import e1200_b32_lower_prefix as lower


ROOT = lower.base.ROOT
EXPECTED = lower.base.EXPECTED
OUTPUT = ROOT / "results/e1208_b32_split_lower_checkpoint.json"
MAIN_NAME = "e1208_b32_lower_main"
TAIL_NAME = "e1208_b32_production_tail"
MIRROR_NAME = "e1208_b32_mirror_trailing"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
BOUNDARY = 510


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def rename(source, name):
    marker = "void e"
    start = source.index(marker) + len("void ")
    end = source.index("(", start)
    return source[:start] + name + source[end:]


def main_source():
    text = rename(lower.source(), MAIN_NAME)
    loop = "for (int output_column = 0; output_column < n - 2; ++output_column)"
    main_loop = (
        f"for (int output_column = 0; output_column < {BOUNDARY}; "
        "++output_column)"
    )
    if text.count(loop) != 1:
        raise RuntimeError("main output loop changed")
    text = text.replace(loop, main_loop, 1)
    predicate = "            && block_count >= 3;"
    bounded = (
        "            && block_count >= 3\n"
        f"            && output_column + 1 < {BOUNDARY};"
    )
    if text.count(predicate) != 1:
        raise RuntimeError("main diamond predicate changed")
    return text.replace(predicate, bounded, 1)


def tail_source():
    text, _ = harness.production_source()
    text = rename(text, TAIL_NAME)
    loop = "for (int output_column = 0; output_column < n - 2; ++output_column)"
    tail_loop = (
        f"for (int output_column = {BOUNDARY}; output_column < n - 2; "
        "++output_column)"
    )
    if text.count(loop) != 1:
        raise RuntimeError("tail output loop changed")
    text = text.replace(loop, tail_loop, 1)
    second = "            output_column > 0"
    second_restart = f"            output_column > {BOUNDARY}"
    if text.count(second) != 1:
        raise RuntimeError("tail restart predicate changed")
    return text.replace(second, second_restart, 1)


MIRROR_SOURCE = rf'''
#include <cuda_runtime.h>
extern "C" __global__ void {MIRROR_NAME}(
    float* __restrict__ matrices, int batch) {{
  constexpr int N = 1024;
  constexpr int BEGIN = {BOUNDARY};
  constexpr int LIVE = N - BEGIN;
  const int matrix = blockIdx.x;
  const int tile_row = blockIdx.y;
  const int tile_column = blockIdx.z;
  if (matrix >= batch || tile_row < tile_column) return;
  const int lane = threadIdx.x;
  const int row_group = threadIdx.y;
  __shared__ float tile[32][33];
  const long long base = (long long)matrix * N * N;
  #pragma unroll
  for (int q = 0; q < 4; ++q) {{
    const int local_row = row_group + q * 8;
    const int local_column = lane;
    const int row = BEGIN + tile_row * 32 + local_row;
    const int column = BEGIN + tile_column * 32 + local_column;
    if (row < N && column < N && row > column)
      tile[local_row][local_column] = matrices[base + (long long)row * N + column];
  }}
  __syncthreads();
  #pragma unroll
  for (int q = 0; q < 4; ++q) {{
    const int local_row = row_group + q * 8;
    const int local_column = lane;
    const int row = BEGIN + tile_column * 32 + local_row;
    const int column = BEGIN + tile_row * 32 + local_column;
    if (row < N && column < N && row < column)
      matrices[base + (long long)row * N + column]
          = tile[local_column][local_row];
  }}
}}
'''


@functools.cache
def main_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(main_source(), MAIN_NAME), MAIN_NAME
    )


@functools.cache
def tail_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(tail_source(), TAIL_NAME), TAIL_NAME
    )


@functools.cache
def mirror_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(MIRROR_SOURCE, MIRROR_NAME), MIRROR_NAME
    )


@torch.no_grad()
def chase(matrix):
    batch = matrix.shape[0]
    output = matrix.clone()
    reflectors = torch.empty(
        (batch, 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    main_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    tiles = (1024 - BOUNDARY + 31) // 32
    mirror_kernel().launch(
        (batch, tiles, tiles), (32, 8, 1), (output, batch)
    )
    tail_kernel().launch(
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


@torch.no_grad()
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
    checker = list(check_implementation(data, output))
    diagnostics = {
        "batch": int(band.shape[0]),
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
        "candidate_asymmetry_max_abs": float(
            (trial[0] - trial[0].mT).abs().amax()
        ),
    }
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    parent_timing = None
    rotations = []
    if checker[0] and stage["paired_saving_median_ms"] >= 0.20:
        parent_timing = harness.paired(
            lambda: parent(data, False), lambda: parent(data, True), 24
        )
        if parent_timing["paired_saving_median_ms"] >= 0.15:
            for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
                rotated = harness.matrix_for(rotation)
                result = parent(rotated, True)
                rotations.append(
                    {
                        "rotation": rotation,
                        "checker": list(check_implementation(rotated, result)),
                    }
                )
    result = {
        "experiment": "E1208 split lower-main B32 checkpoint",
        "submission_sha256": EXPECTED,
        "diagnostics": diagnostics,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": (
            "PROMOTE"
            if len(rotations) == 8
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
