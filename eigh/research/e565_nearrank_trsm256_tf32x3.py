"""E565: TF32x3 owned rank-256 RHS TRSM for nearrank1024 CQR.

The production owned POTRF is already TF32x3, but its fast tall-RHS solve is
TF32x1.  This research kernel keeps the same panel schedule and accumulates
A_hi B_hi + A_lo B_hi + A_hi B_lo with FP32 accumulators.
"""

from __future__ import annotations

import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAME = "e565_right_trsm256_wmma_tf32x3_w4"
SOURCE = sub._E084_TENSOR_TRSM256_SOURCE.replace(
    "right_trsm256_wmma_tf32x1_w4", NAME, 1
)
SOURCE = SOURCE.replace(
    """  float* a_hi = stage + (warp * 3 + 0) * TILE;
  float* b0_hi = stage + (warp * 3 + 1) * TILE;
  float* b1_hi = stage + (warp * 3 + 2) * TILE;
""",
    """  float* a_hi = stage + (warp * 6 + 0) * TILE;
  float* a_lo = stage + (warp * 6 + 1) * TILE;
  float* b0_hi = stage + (warp * 6 + 2) * TILE;
  float* b0_lo = stage + (warp * 6 + 3) * TILE;
  float* b1_hi = stage + (warp * 6 + 4) * TILE;
  float* b1_lo = stage + (warp * 6 + 5) * TILE;
""",
    1,
)
SOURCE = SOURCE.replace(
    """        const float b0 = rhs[(panel + i) * ROWS + j];
        const float b1 = rhs[(panel + i) * ROWS + 16 + j];
        a_hi[index] = wmma::__float_to_tf32(av);
        b0_hi[index] = -wmma::__float_to_tf32(b0);
        b1_hi[index] = -wmma::__float_to_tf32(b1);
""",
    """        const float b0 = -rhs[(panel + i) * ROWS + j];
        const float b1 = -rhs[(panel + i) * ROWS + 16 + j];
        const float ah = wmma::__float_to_tf32(av);
        const float b0h = wmma::__float_to_tf32(b0);
        const float b1h = wmma::__float_to_tf32(b1);
        a_hi[index] = ah;
        a_lo[index] = wmma::__float_to_tf32(av - ah);
        b0_hi[index] = b0h;
        b0_lo[index] = wmma::__float_to_tf32(b0 - b0h);
        b1_hi[index] = b1h;
        b1_lo[index] = wmma::__float_to_tf32(b1 - b1h);
""",
    1,
)
SOURCE = SOURCE.replace(
    """        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> ah;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b0h, b1h;
        wmma::load_matrix_sync(ah, a_hi + k0, 16);
        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);
        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);
        wmma::mma_sync(c0, ah, b0h, c0);
        wmma::mma_sync(c1, ah, b1h, c1);
""",
    """        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> ah, al;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b0h, b0l, b1h, b1l;
        wmma::load_matrix_sync(ah, a_hi + k0, 16);
        wmma::load_matrix_sync(al, a_lo + k0, 16);
        wmma::load_matrix_sync(b0h, b0_hi + k0 * 16, 16);
        wmma::load_matrix_sync(b0l, b0_lo + k0 * 16, 16);
        wmma::load_matrix_sync(b1h, b1_hi + k0 * 16, 16);
        wmma::load_matrix_sync(b1l, b1_lo + k0 * 16, 16);
        wmma::mma_sync(c0, ah, b0h, c0);
        wmma::mma_sync(c0, al, b0h, c0);
        wmma::mma_sync(c0, ah, b0l, c0);
        wmma::mma_sync(c1, ah, b1h, c1);
        wmma::mma_sync(c1, al, b1h, c1);
        wmma::mma_sync(c1, ah, b1l, c1);
""",
    1,
)


def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(SOURCE, NAME), NAME)


@torch.no_grad()
def trsm(matrix, lower, *, source_rows, source_columns, row_offset, column_offset,
         rows, destination=None, destination_column_offset=0):
    if destination is None:
        destination = torch.empty((matrix.shape[0], rows, 256), device=matrix.device)
    destination_columns = destination.shape[-1]
    kernel().launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix, lower, destination, matrix.shape[0], source_rows,
            source_columns, row_offset, column_offset, rows,
            destination_columns, destination_column_offset,
        ),
        shared_mem=(256 * 32 + 4 * 6 * 256) * 4,
    )
    return destination[:, :, destination_column_offset:destination_column_offset + 256]


@torch.no_grad()
def call(data, mode):
    original_trsm = sub._e084_trsm256_tensor_strided
    original_candidate = sub.nearrank1024_qr_candidate
    calls = {"count": 0}

    def selected(matrix, **kwargs):
        index = calls["count"]
        calls["count"] += 1
        use_owned = mode == "both" or (mode == "second" and index == 1)
        if use_owned:
            return sub._e084_cholesky_orthonormalize256(matrix, **kwargs)
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    def candidate(matrix, **kwargs):
        kwargs["cholesky_fn"] = selected
        return original_candidate(matrix, **kwargs)

    sub._e084_trsm256_tensor_strided = trsm
    sub.nearrank1024_qr_candidate = candidate
    try:
        return sub.custom_kernel(data)
    finally:
        sub.nearrank1024_qr_candidate = original_candidate
        sub._e084_trsm256_tensor_strided = original_trsm


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 0, benchmark_input_seed(770005), "nearrank")
    functions = {
        "production": lambda: sub.custom_kernel(data),
        "second_x3": lambda: call(data, "second"),
        "both_x3": lambda: call(data, "both"),
    }
    for function in functions.values(): function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    outputs = {}
    order = tuple(functions)
    for repeat in range(16):
        sequence = order if repeat % 2 == 0 else tuple(reversed(order))
        for name in sequence:
            clear_l2_cache()
            start = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True)
            start.record(); outputs[name] = functions[name](); end.record(); end.synchronize()
            samples[name].append(start.elapsed_time(end))
    for name in functions:
        print(name, statistics.median(samples[name]), samples[name], check_implementation(data, outputs[name]), flush=True)


if __name__ == "__main__":
    main()
