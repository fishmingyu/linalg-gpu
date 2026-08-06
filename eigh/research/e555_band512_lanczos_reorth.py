"""Periodic full-MGS stabilization screen for E553 band Lanczos."""

from __future__ import annotations

import functools
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e553_band512_lanczos import SOURCE
from utils import clear_l2_cache


INSERT = r'''
    if (step > 0 && step % REORTH_INTERVAL == 0) {
      // Two MGS passes keep the periodic checkpoint itself well conditioned.
      for (int pass = 0; pass < 2; ++pass) {
        for (int column = 0; column < step; ++column) {
          const float dot = block_sum(
              q_current * basis[base + (long long)row * N + column],
              partial, scalar);
          q_current -= dot * basis[base + (long long)row * N + column];
        }
      }
      const float inverse = rsqrtf(fmaxf(
          block_sum(q_current * q_current, partial, scalar), 1.0e-30f));
      q_current *= inverse;
      q_shared[row] = q_current;
      __syncthreads();
    }
'''


@functools.cache
def kernel(interval: int):
    name = f"e555_band512_lanczos_reorth{interval}"
    marker = "  for (int step = 0; step < N; ++step) {\n"
    source = SOURCE.replace(
        marker,
        marker + INSERT.replace("REORTH_INTERVAL", str(interval)),
        1,
    ).replace("e553_band512_full_lanczos_b16", name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(matrix: torch.Tensor, interval: int):
    basis = torch.empty_like(matrix)
    tri = torch.zeros_like(matrix)
    kernel(interval).launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, basis, tri),
    )
    return basis, tri


@torch.no_grad()
def solve(matrix: torch.Tensor, interval: int):
    basis, tri = reduce(matrix, interval)
    vectors = torch.empty_like(matrix)
    values = torch.empty((matrix.shape[0], 512), device=matrix.device)
    workspace = torch.empty_like(matrix)
    sub._e187_mixed_tridiag24_kernel().launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (tri, vectors, values, workspace),
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    vectors = basis @ vectors
    torch.set_float32_matmul_precision(previous)
    return vectors, values


def timed(function, repeats=5):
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
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    matrix = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    identity = torch.eye(512, device=matrix.device)
    for interval in (64, 32, 16, 8):
        basis, _ = reduce(matrix, interval)
        orth = (basis.mT @ basis - identity).abs().sum(1).amax()
        median, samples = timed(lambda i=interval: solve(matrix, i))
        output = solve(matrix, interval)
        print(
            f"interval={interval} orth_l1={float(orth):.6g} "
            f"median={median:.4f} samples={samples} "
            f"check={check_implementation(matrix, output)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
