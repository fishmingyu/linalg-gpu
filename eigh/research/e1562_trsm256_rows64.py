"""E1562: 64-row WMMA tiling for the shared right-TRSM256 kernel."""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e7189119afa1d5df07d82f1c800759f708f4d4032552da9ce5b519e77a579559"
OUTPUT = ROOT / "results/e1562_trsm256_rows64.json"
ORIGINAL = sub._e084_trsm256_tensor_strided


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source_for(warps):
    threads = warps * 32
    name = f"e1562_right_trsm256_rows64_w{warps}"
    source = sub._E084_TENSOR_TRSM256_SOURCE
    replacements = (
        ("right_trsm256_wmma_tf32x1_w4", name),
        ("constexpr int ROWS = 32;", "constexpr int ROWS = 64;"),
        ("constexpr int WARPS = 4;", f"constexpr int WARPS = {warps};"),
        ("__launch_bounds__(512, 1)", f"__launch_bounds__({threads}, 1)"),
        ("float* a_hi = stage + (warp * 3 + 0) * TILE;\n  float* b0_hi = stage + (warp * 3 + 1) * TILE;\n  float* b1_hi = stage + (warp * 3 + 2) * TILE;",
         "float* a_hi = stage + (warp * 5 + 0) * TILE;\n  float* b0_hi = stage + (warp * 5 + 1) * TILE;\n  float* b1_hi = stage + (warp * 5 + 2) * TILE;\n  float* b2_hi = stage + (warp * 5 + 3) * TILE;\n  float* b3_hi = stage + (warp * 5 + 4) * TILE;"),
        ("const float b1 = rhs[(panel + i) * ROWS + 16 + j];\n        a_hi[index] = wmma::__float_to_tf32(av);\n        b0_hi[index] = -wmma::__float_to_tf32(b0);\n        b1_hi[index] = -wmma::__float_to_tf32(b1);",
         "const float b1 = rhs[(panel + i) * ROWS + 16 + j];\n        const float b2 = rhs[(panel + i) * ROWS + 32 + j];\n        const float b3 = rhs[(panel + i) * ROWS + 48 + j];\n        a_hi[index] = wmma::__float_to_tf32(av);\n        b0_hi[index] = -wmma::__float_to_tf32(b0);\n        b1_hi[index] = -wmma::__float_to_tf32(b1);\n        b2_hi[index] = -wmma::__float_to_tf32(b2);\n        b3_hi[index] = -wmma::__float_to_tf32(b3);"),
        ("wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;",
         "wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1, c2, c3;"),
        ("wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,\n                             ROWS, wmma::mem_row_major);",
         "wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,\n                             ROWS, wmma::mem_row_major);\n      wmma::load_matrix_sync(c2, rhs + output_column * ROWS + 32,\n                             ROWS, wmma::mem_row_major);\n      wmma::load_matrix_sync(c3, rhs + output_column * ROWS + 48,\n                             ROWS, wmma::mem_row_major);"),
        ("wmma::precision::tf32, wmma::row_major> b0h, b1h;",
         "wmma::precision::tf32, wmma::row_major> b0h, b1h, b2h, b3h;"),
        ("wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n        wmma::mma_sync(c0, ah, b0h, c0);\n        wmma::mma_sync(c1, ah, b1h, c1);",
         "wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n        wmma::load_matrix_sync(b2h, b2_hi + k0 * 16, 16);\n        wmma::load_matrix_sync(b3h, b3_hi + k0 * 16, 16);\n        wmma::mma_sync(c0, ah, b0h, c0);\n        wmma::mma_sync(c1, ah, b1h, c1);\n        wmma::mma_sync(c2, ah, b2h, c2);\n        wmma::mma_sync(c3, ah, b3h, c3);"),
        ("wmma::store_matrix_sync(rhs + output_column * ROWS + 16,\n                              c1, ROWS, wmma::mem_row_major);",
         "wmma::store_matrix_sync(rhs + output_column * ROWS + 16,\n                              c1, ROWS, wmma::mem_row_major);\n      wmma::store_matrix_sync(rhs + output_column * ROWS + 32,\n                              c2, ROWS, wmma::mem_row_major);\n      wmma::store_matrix_sync(rhs + output_column * ROWS + 48,\n                              c3, ROWS, wmma::mem_row_major);"),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"anchor drift: {old[:80]}")
        source = source.replace(old, new, 1)
    return name, source


@lru_cache(None)
def kernel(warps):
    name, source = source_for(warps)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def shared_bytes(warps):
    return (256 * 64 + warps * 5 * 256) * 4


def source16_for(warps):
    threads = warps * 32
    name = f"e1563_right_trsm256_rows16_w{warps}"
    source = sub._E084_TENSOR_TRSM256_SOURCE
    replacements = (
        ("right_trsm256_wmma_tf32x1_w4", name),
        ("constexpr int ROWS = 32;", "constexpr int ROWS = 16;"),
        ("constexpr int WARPS = 4;", f"constexpr int WARPS = {warps};"),
        ("__launch_bounds__(512, 1)", f"__launch_bounds__({threads}, 1)"),
        ("float* a_hi = stage + (warp * 3 + 0) * TILE;\n  float* b0_hi = stage + (warp * 3 + 1) * TILE;\n  float* b1_hi = stage + (warp * 3 + 2) * TILE;",
         "float* a_hi = stage + (warp * 2 + 0) * TILE;\n  float* b0_hi = stage + (warp * 2 + 1) * TILE;"),
        ("        const float b1 = rhs[(panel + i) * ROWS + 16 + j];\n", ""),
        ("        b1_hi[index] = -wmma::__float_to_tf32(b1);\n", ""),
        ("wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0, c1;",
         "wmma::fragment<wmma::accumulator, 16, 16, 8, float> c0;"),
        ("      wmma::load_matrix_sync(c1, rhs + output_column * ROWS + 16,\n                             ROWS, wmma::mem_row_major);\n", ""),
        ("wmma::precision::tf32, wmma::row_major> b0h, b1h;",
         "wmma::precision::tf32, wmma::row_major> b0h;"),
        ("        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);\n", ""),
        ("        wmma::mma_sync(c1, ah, b1h, c1);\n", ""),
        ("      wmma::store_matrix_sync(rhs + output_column * ROWS + 16,\n                              c1, ROWS, wmma::mem_row_major);\n", ""),
    )
    for old, new in replacements:
        if source.count(old) != 1:
            raise RuntimeError(f"rows16 anchor drift: {old[:80]}")
        source = source.replace(old, new, 1)
    return name, source


@lru_cache(None)
def kernel16(warps):
    name, source = source16_for(warps)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def shared16_bytes(warps):
    return (256 * 16 + warps * 2 * 256) * 4


@torch.no_grad()
def candidate(matrix, lower, *, source_rows, source_columns, row_offset,
              column_offset, rows, destination=None, destination_column_offset=0,
              warps=4):
    if destination is None:
        destination = torch.empty((matrix.shape[0], rows, 256), device=matrix.device, dtype=matrix.dtype)
    destination_columns = destination.shape[-1]
    kernel(warps).launch(
        (matrix.shape[0], (rows + 63) // 64, 1), (warps * 32, 1, 1),
        (matrix, lower, destination, matrix.shape[0], source_rows, source_columns,
         row_offset, column_offset, rows, destination_columns, destination_column_offset),
        shared_mem=shared_bytes(warps),
    )
    return destination[:, :, destination_column_offset:destination_column_offset + 256]


@torch.no_grad()
def candidate16(matrix, lower, *, source_rows, source_columns, row_offset,
                column_offset, rows, destination=None, destination_column_offset=0,
                warps=4):
    if destination is None:
        destination = torch.empty((matrix.shape[0], rows, 256), device=matrix.device, dtype=matrix.dtype)
    destination_columns = destination.shape[-1]
    kernel16(warps).launch(
        (matrix.shape[0], (rows + 15) // 16, 1), (warps * 32, 1, 1),
        (matrix, lower, destination, matrix.shape[0], source_rows, source_columns,
         row_offset, column_offset, rows, destination_columns, destination_column_offset),
        shared_mem=shared16_bytes(warps),
    )
    return destination[:, :, destination_column_offset:destination_column_offset + 256]


@torch.no_grad()
def capture():
    data = generate_input(60, 1024, 2, benchmark_input_seed(75342), "dense")
    box = {}
    def wrapper(matrix, lower, **kwargs):
        box["matrix"] = matrix.detach().clone(); box["lower"] = lower.detach().clone()
        box["kwargs"] = {key: value for key, value in kwargs.items() if key != "destination"}
        box["kwargs"]["destination_column_offset"] = 0
        return ORIGINAL(matrix, lower, **kwargs)
    sub._e084_trsm256_tensor_strided = wrapper
    try: sub.custom_kernel(data)
    finally: sub._e084_trsm256_tensor_strided = ORIGINAL
    torch.cuda.synchronize()
    return data, box


def elapsed(fn):
    begin = torch.cuda.Event(True); end = torch.cuda.Event(True)
    begin.record(); output = fn(); end.record(); end.synchronize(); del output
    return float(begin.elapsed_time(end))


def measure(fn, repeats=32):
    for _ in range(5): fn()
    samples = [elapsed(fn) for _ in range(repeats)]
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main():
    if digest() != EXPECTED: raise RuntimeError(digest())
    data, box = capture(); matrix, lower, kwargs = box["matrix"], box["lower"], box["kwargs"]
    baseline = ORIGINAL(matrix, lower, **kwargs)
    rows = []
    for warps in (4, 8):
        output = candidate(matrix, lower, **kwargs, warps=warps)
        row = {
            "warps": warps, "shared_bytes": shared_bytes(warps),
            "max_abs_diff": float((baseline - output).abs().amax()),
            "baseline_timing": measure(lambda: ORIGINAL(matrix, lower, **kwargs)),
            "candidate_timing": measure(lambda w=warps: candidate(matrix, lower, **kwargs, warps=w)),
        }
        rows.append(row); print(json.dumps(row), flush=True)
    for warps in (4, 8):
        output = candidate16(matrix, lower, **kwargs, warps=warps)
        row = {
            "rows": 16, "warps": warps, "shared_bytes": shared16_bytes(warps),
            "max_abs_diff": float((baseline - output).abs().amax()),
            "baseline_timing": measure(lambda: ORIGINAL(matrix, lower, **kwargs)),
            "candidate_timing": measure(lambda w=warps: candidate16(matrix, lower, **kwargs, warps=w)),
        }
        rows.append(row); print(json.dumps(row), flush=True)
    result = {"experiment": "E1562 right-TRSM256 rows64", "submission_sha256": EXPECTED,
              "captured_shape": list(matrix.shape), "rows": rows, "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__": main()
