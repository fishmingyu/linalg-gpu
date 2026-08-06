"""Stable-residual reorthogonalization screen for native-band Lanczos.

E555 changed ``q_current`` at periodic checkpoints and then continued the
three-term recurrence with the old ``beta_previous``.  That does not preserve
the Lanczos relation.  This experiment instead reorthogonalizes the newly
formed residual *before* it is normalized into the next basis vector.

The experiment is deliberately research-only.  It compares windowed and full
MGS in one persistent CTA per matrix, records the dropped reorthogonalization
coefficients, and applies the raw official checker before any parent test.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import statistics
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e553_band512_lanczos import SOURCE as LANCZOS_SOURCE
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = (
    "1862646e82a51ee4fb477f88e80a951b653b6a1795d4c6f8c77e442eb1333acc"
)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def require_source_hash() -> None:
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"submission.py changed: expected {EXPECTED_HASH}, got {actual}"
        )


RESIDUAL_REORTH = r'''
    float correction_l1 = 0.0f;
    if (step + 1 < N) {
      const int first_column = max(0, step + 1 - REORTH_WINDOW);
      #pragma unroll 1
      for (int pass = 0; pass < REORTH_PASSES; ++pass) {
        #pragma unroll 1
        for (int column = first_column; column <= step; ++column) {
          const float coefficient = block_sum(
              work * basis[base + (long long)row * N + column],
              partial, scalar);
          work -= coefficient * basis[base + (long long)row * N + column];
          correction_l1 += fabsf(coefficient);
        }
      }
    }
    const float norm2 = block_sum(work * work, partial, scalar);
    const float beta = sqrtf(fmaxf(norm2, 1.0e-30f));
    if (row == 0)
      corrections[(long long)batch * N + step] = correction_l1;
'''


@functools.cache
def kernel(window: int, passes: int):
    if not (1 <= window <= 512):
        raise ValueError(window)
    if passes not in (1, 2):
        raise ValueError(passes)
    name = f"e578_band512_residual_mgs_w{window}_p{passes}"
    source = LANCZOS_SOURCE
    source = source.replace(
        "float* __restrict__ tridiagonal) {",
        "float* __restrict__ tridiagonal,\n"
        "    float* __restrict__ corrections) {",
        1,
    )
    old = '''    const float norm2 = block_sum(work * work, partial, scalar);
    const float beta = sqrtf(fmaxf(norm2, 1.0e-30f));
'''
    if old not in source:
        raise RuntimeError("Lanczos residual template changed")
    source = source.replace(old, RESIDUAL_REORTH, 1)
    source = source.replace(
        "e553_band512_full_lanczos_b16", name, 1
    )
    source = source.replace("REORTH_WINDOW", str(window))
    source = source.replace("REORTH_PASSES", str(passes))
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def reduce(matrix: torch.Tensor, window: int, passes: int):
    basis = torch.empty_like(matrix)
    tridiagonal = torch.zeros_like(matrix)
    corrections = torch.empty(
        (matrix.shape[0], 512), device=matrix.device, dtype=matrix.dtype
    )
    kernel(window, passes).launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (matrix, basis, tridiagonal, corrections),
    )
    return basis, tridiagonal, corrections


@torch.no_grad()
def solve(matrix: torch.Tensor, window: int, passes: int):
    basis, tridiagonal, corrections = reduce(matrix, window, passes)
    vectors = torch.empty_like(matrix)
    values = torch.empty(
        (matrix.shape[0], 512), device=matrix.device, dtype=matrix.dtype
    )
    workspace = torch.empty_like(matrix)
    sub._e187_mixed_tridiag24_kernel().launch(
        (matrix.shape[0], 1, 1),
        (512, 1, 1),
        (tridiagonal, vectors, values, workspace),
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        vectors = basis @ vectors
    finally:
        torch.set_float32_matmul_precision(previous)
    return (vectors, values), (basis, tridiagonal, corrections)


def timed(function, repeats: int):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(begin.elapsed_time(end))
        del output
    return statistics.median(samples), samples


@torch.no_grad()
def basis_diagnostics(
    matrix: torch.Tensor,
    basis: torch.Tensor,
    tridiagonal: torch.Tensor,
    corrections: torch.Tensor,
):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        identity = torch.eye(512, device=matrix.device)
        orth_l1 = (basis.mT @ basis - identity).abs().sum(dim=1).amax()
        relation = matrix @ basis - basis @ tridiagonal
        relation_l1 = relation.abs().sum(dim=1).amax()
        matrix_l1 = matrix.abs().sum(dim=1).amax().clamp_min(1.0e-30)
        relation_relative = relation_l1 / matrix_l1
    finally:
        torch.set_float32_matmul_precision(previous)
    return {
        "orth_l1": float(orth_l1),
        "relation_l1": float(relation_l1),
        "relation_relative": float(relation_relative),
        "correction_step_max": float(corrections.amax()),
        "correction_row_l1_max": float(corrections.sum(dim=1).amax()),
    }


@torch.no_grad()
def production_band(matrix: torch.Tensor):
    empty = matrix[:0]
    return sub._mixed512_owned_exact_packed(empty, matrix, 0)[1]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--windows", default="32,64,128,256,512")
    parser.add_argument("--passes", default="1")
    parser.add_argument("--batch-limit", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    require_source_hash()
    seed = benchmark_input_seed(770001)
    data = generate_input(640, 512, 2, seed, "mixed")
    matrix = data[sub.mixed_profile_masks(data)["band"]].contiguous()
    if args.batch_limit:
        matrix = matrix[: args.batch_limit].contiguous()
    print(
        f"source_hash={source_hash()} seed={seed} batch={matrix.shape[0]}",
        flush=True,
    )
    baseline_ms, baseline_samples = timed(
        lambda: production_band(matrix), args.repeats
    )
    baseline_output = production_band(matrix)
    print(
        f"production median={baseline_ms:.6f} samples={baseline_samples} "
        f"check={check_implementation(matrix, baseline_output)}",
        flush=True,
    )

    windows = [int(value) for value in args.windows.split(",")]
    passes_values = [int(value) for value in args.passes.split(",")]
    for passes in passes_values:
        for window in windows:
            reduce_ms, reduce_samples = timed(
                lambda w=window, p=passes: reduce(matrix, w, p),
                args.repeats,
            )
            solve_ms, solve_samples = timed(
                lambda w=window, p=passes: solve(matrix, w, p)[0],
                args.repeats,
            )
            output, state = solve(matrix, window, passes)
            diagnostics = basis_diagnostics(matrix, *state)
            strict = check_implementation(matrix, output)
            print(
                f"window={window} passes={passes} "
                f"reduce_median={reduce_ms:.6f} "
                f"reduce_samples={reduce_samples} "
                f"solve_median={solve_ms:.6f} "
                f"solve_samples={solve_samples} "
                f"diagnostics={diagnostics} check={strict}",
                flush=True,
            )
    require_source_hash()


if __name__ == "__main__":
    main()
