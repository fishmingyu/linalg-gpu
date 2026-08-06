"""Fuse the two 256-column TRSMs and the L10 update of CQR512."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


NAME = "e459_right_trsm512_fused_wmma_tf32x1_w4"


def source() -> str:
    result = sub._E084_TENSOR_TRSM256_SOURCE
    result = result.replace("constexpr int N = 256;", "constexpr int N = 512;")
    result = result.replace(
        "right_trsm256_wmma_tf32x1_w4", NAME
    )
    result = result.replace(
        "    const float* __restrict__ lower,\n"
        "    float* __restrict__ output,",
        "    const float* __restrict__ lower00,\n"
        "    const float* __restrict__ lower10,\n"
        "    const float* __restrict__ lower11,\n"
        "    float* __restrict__ output,",
    )
    helper = r'''
__device__ __forceinline__ float factor_value512(
    const float* lower00,
    const float* lower10,
    const float* lower11,
    int row,
    int column) {
  if (row < 256)
    return lower00[row * 256 + column];
  if (column < 256)
    return lower10[(row - 256) * 256 + column];
  return lower11[(row - 256) * 256 + column - 256];
}
'''
    marker = 'extern "C"'
    location = result.index(marker)
    result = result[:location] + helper + "\n" + result[location:]
    result = result.replace(
        "  const float* factor = lower + (long long)matrix_id * NN;",
        "  lower00 += (long long)matrix_id * 256 * 256;\n"
        "  lower10 += (long long)matrix_id * 256 * 256;\n"
        "  lower11 += (long long)matrix_id * 256 * 256;",
    )
    result = result.replace(
        "factor[column * N + k]",
        "factor_value512(lower00, lower10, lower11, column, k)",
    )
    result = result.replace(
        "factor[column * N + column]",
        "factor_value512(lower00, lower10, lower11, column, column)",
    )
    result = result.replace(
        "factor[(output_column + i) * N + panel + j]",
        "factor_value512(lower00, lower10, lower11, "
        "output_column + i, panel + j)",
    )
    if "factor[" in result:
        raise RuntimeError("unconverted factor access in fused TRSM source")
    return result


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def fused_solve(matrix: torch.Tensor, factors) -> torch.Tensor:
    lower00, lower10, lower11 = factors
    batch, rows, columns = matrix.shape
    if columns != 512:
        raise ValueError("fused solve requires a 512-column RHS")
    output = torch.empty_like(matrix)
    kernel().launch(
        (batch, (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix,
            lower00,
            lower10,
            lower11,
            output,
            batch,
            rows,
            columns,
            0,
            0,
            rows,
            columns,
            0,
        ),
        shared_mem=(512 * 32 + 4 * 3 * 256) * 4,
    )
    return output


@contextmanager
def patched():
    original = sub._e084_solve512
    sub._e084_solve512 = fused_solve
    try:
        yield
    finally:
        sub._e084_solve512 = original


def timed(function, repeats=11):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(True)
        end = torch.cuda.Event(True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 2, benchmark_input_seed(75342))
    rhs = data[:, :, :512].contiguous()
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = rhs.mT @ rhs
    factors = sub._e084_factor512(gram, 1.0e-6)
    torch.set_float32_matmul_precision(previous)
    reference = sub._e084_solve512(rhs, factors)
    candidate = fused_solve(rhs, factors)
    print(
        f"isolated_maxdiff={float((reference-candidate).abs().amax()):.6g}",
        flush=True,
    )
    for name, function in (
        ("reference_solve", lambda: sub._e084_solve512(rhs, factors)),
        ("fused_solve", lambda: fused_solve(rhs, factors)),
        ("production_parent", lambda: sub._dense_1024_specialized(data)),
    ):
        median, samples = timed(function)
        print(f"{name} median={median:.4f} samples={samples}", flush=True)
    with patched():
        median, samples = timed(lambda: sub._dense_1024_specialized(data))
        output = sub._dense_1024_specialized(data)
    print(
        f"fused_parent median={median:.4f} samples={samples} "
        f"check={check_implementation(data, output)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
