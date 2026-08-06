"""E779 economics screen for 64 sequential signed DPR1 updates.

This is deliberately an optimistic throughput floor.  It benchmarks the
unavoidable rational reductions for 38 bisection rounds at one rank-one
level, plus the two possible eigenbasis propagation strategies.  It does not
modify production and does not claim numerical correctness for FP32 roots.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research.e757_block_secular_cluster_repair import setup
from utils import clear_l2_cache


EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
OUTPUT = ROOT / "results/e779_signed_dpr1_economics.json"
SYMBOL = "e779_signed_dpr1_roots38_fp32"
N = 1024
RANK = 64
STEPS = 38


SOURCE = rf'''#include <cuda_runtime.h>

extern "C" __global__ __launch_bounds__(256, 2)
void {SYMBOL}(
    const float* __restrict__ diagonal,
    const float* __restrict__ weight_square,
    const float* __restrict__ initial_lower,
    const float* __restrict__ initial_upper,
    float* __restrict__ roots,
    int batch) {{
  constexpr int N = 1024;
  constexpr int STEPS = 38;
  const int program = (int)blockIdx.x;
  const int matrix = program / N;
  const int root = program - matrix * N;
  if (matrix >= batch) return;
  const int tid = (int)threadIdx.x;
  const int lane = tid & 31;
  const int warp = tid >> 5;
  const long long base = (long long)matrix * N;
  __shared__ float pole[N];
  __shared__ float numerator[N];
  __shared__ float warp_sum[8];
  __shared__ float lower;
  __shared__ float upper;
  __shared__ float midpoint;
  __shared__ float secular;

  for (int k = tid; k < N; k += 256) {{
    pole[k] = diagonal[base + k];
    numerator[k] = weight_square[base + k];
  }}
  if (tid == 0) {{
    lower = initial_lower[base + root];
    upper = initial_upper[base + root];
  }}
  __syncthreads();

  #pragma unroll 1
  for (int step = 0; step < STEPS; ++step) {{
    if (tid == 0) midpoint = 0.5f * (lower + upper);
    __syncthreads();
    float sum = 0.0f;
    #pragma unroll
    for (int item = 0; item < 4; ++item) {{
      const int k = tid + item * 256;
      sum = fmaf(numerator[k], 1.0f / (pole[k] - midpoint), sum);
    }}
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
      sum += __shfl_down_sync(0xffffffff, sum, offset);
    if (lane == 0) warp_sum[warp] = sum;
    __syncthreads();
    if (warp == 0) {{
      float total = lane < 8 ? warp_sum[lane] : 0.0f;
      #pragma unroll
      for (int offset = 16; offset > 0; offset >>= 1)
        total += __shfl_down_sync(0xffffffff, total, offset);
      if (lane == 0) secular = 1.0f + total;
    }}
    __syncthreads();
    // The direction is immaterial to the throughput floor.  The kernel still
    // executes the exact dependent 38-round rational-reduction workload.
    if (tid == 0) {{
      if (secular > 0.0f) upper = midpoint;
      else lower = midpoint;
    }}
    __syncthreads();
  }}
  if (tid == 0) roots[base + root] = 0.5f * (lower + upper);
}}
'''


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def median_event_ms(function, warmup=3, repeats=9):
    for _ in range(warmup):
        function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
    return {
        "median_ms": float(torch.tensor(samples).median()),
        "minimum_ms": min(samples),
        "maximum_ms": max(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    watchdog("startup")
    if int(torch.cuda.current_stream().cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("default stream required")
    exact, native, dense, panels, band, q0, q1, l0, l1, coupling = setup()
    batch = int(band.shape[0])

    raw_weight = torch.zeros(
        (batch, N, RANK), device=band.device, dtype=torch.float32
    )
    raw_weight[:, :512, :32] = q0[:, 480:512].transpose(1, 2)
    corner = band[:, 480:512, 512:544]
    raw_weight[:, 512:, 32:] = torch.bmm(
        q1[:, :32].transpose(1, 2), corner.transpose(1, 2)
    )
    raw_diagonal = torch.cat((l0, l1), dim=1)
    order = raw_diagonal.argsort(dim=1)
    diagonal = raw_diagonal.gather(1, order).contiguous()
    weight = raw_weight.gather(
        1, order[:, :, None].expand(-1, -1, RANK)
    )
    # First +1 eigenvector of [[0,I],[I,0]].  Using one actual signed column
    # is sufficient for the per-level arithmetic floor; later levels have the
    # same fixed shapes after their dependent basis transforms.
    signed = (weight[:, :, 0] + weight[:, :, 32]) * (2.0 ** -0.5)
    weight_square = signed.square().contiguous()
    target = torch.arange(N, device=band.device)[None].expand(batch, -1)
    lower_index = (target - 1).clamp(0, N - 1)
    upper_index = (target + 1).clamp(0, N - 1)
    lower = diagonal.gather(1, lower_index) - 1.0e-3
    upper = diagonal.gather(1, upper_index) + 1.0e-3
    roots = torch.empty_like(diagonal)

    image = sub._fast_nvrtc_compile(SOURCE, SYMBOL)
    kernel = sub.CUDAKernel(image, SYMBOL)

    def roots_one_level():
        kernel.launch(
            (batch * N, 1, 1), (256, 1, 1),
            (diagonal, weight_square, lower, upper, roots, batch),
        )
        return roots

    roots_timing = median_event_ms(roots_one_level, warmup=2, repeats=7)
    roots_timing["projected_64_levels_ms"] = (
        RANK * roots_timing["median_ms"]
    )
    roots_timing["rational_terms_per_level"] = batch * N * N * STEPS
    roots_timing["rational_terms_all_levels"] = (
        batch * N * N * STEPS * RANK
    )
    print({"roots38_one_level": roots_timing}, flush=True)

    # Optimistic explicit-basis floor.  Reusing one resident dense matrix is
    # faster than reading 64 distinct stage matrices and therefore remains a
    # valid lower-bound screen for Q <- Q @ Q_stage at every DPR1 level.
    basis = torch.randn(
        (batch, N, N), device=band.device, dtype=torch.float32
    ) * (N ** -0.5)
    accumulator = torch.eye(N, device=band.device).expand(
        batch, -1, -1
    ).contiguous()
    temporary = torch.empty_like(accumulator)

    def full_basis_64():
        nonlocal accumulator, temporary
        for _ in range(RANK):
            torch.bmm(accumulator, basis, out=temporary)
            accumulator, temporary = temporary, accumulator
        return accumulator

    previous_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    full_basis_timing = median_event_ms(
        full_basis_64, warmup=1, repeats=5
    )
    print({"full_basis_64": full_basis_timing}, flush=True)

    # Eigenvalues-only path: transform all not-yet-applied signed update
    # vectors through each dense DPR1 eigenbasis.  Widths fall 63..1.
    source_vectors = torch.randn(
        (batch, N, RANK), device=band.device, dtype=torch.float32
    )
    transformed = torch.empty_like(source_vectors)
    basis_t = basis.transpose(1, 2)

    def remaining_vectors():
        for width in range(RANK - 1, 0, -1):
            torch.bmm(
                basis_t,
                source_vectors[:, :, :width],
                out=transformed[:, :, :width],
            )
        return transformed

    remaining_timing = median_event_ms(
        remaining_vectors, warmup=1, repeats=7
    )
    torch.backends.cuda.matmul.allow_tf32 = previous_tf32
    remaining_timing["full_1024_gemm_equivalent"] = (
        sum(range(1, RANK)) / N
    )
    print({"remaining_vectors": remaining_timing}, flush=True)

    budget = {
        "production_exact31_ms": 43.194,
        "fixed_premerge_ms": 22.915,
        "merge_break_even_ms": 20.28,
        "merge_for_5ms_saving_ms": 15.28,
        "merge_for_10ms_saving_ms": 10.28,
    }
    roots_floor = roots_timing["projected_64_levels_ms"]
    eigenvalues_only_floor = roots_floor + remaining_timing["median_ms"]
    explicit_basis_floor = roots_floor + full_basis_timing["median_ms"]
    result = {
        "experiment": "E779 signed sequential DPR1 economics screen",
        "submission_sha256": EXPECTED_HASH,
        "batch": batch,
        "rank_one_levels": RANK,
        "bisection_steps_per_level": STEPS,
        "cuda": {
            "symbol": SYMBOL,
            "grid": "one CTA per root, 38 dependent rounds fused",
            "block_threads": 256,
            "precision": "FP32 optimistic throughput floor",
            "secondary_streams": False,
        },
        "roots38_one_level": roots_timing,
        "explicit_full_basis_64_updates": full_basis_timing,
        "remaining_update_vector_transforms": remaining_timing,
        "economics": {
            **budget,
            "eigenvalues_only_path_floor_ms": eigenvalues_only_floor,
            "explicit_basis_path_floor_ms": explicit_basis_floor,
            "whole_solver_eigenvalues_only_floor_ms": (
                budget["fixed_premerge_ms"] + eigenvalues_only_floor
            ),
            "whole_solver_explicit_basis_floor_ms": (
                budget["fixed_premerge_ms"] + explicit_basis_floor
            ),
        },
        "omitted_work_from_floor": [
            "64 dependent updates of diagonal poles",
            "forming and normalizing 64 dense Cauchy eigenvector matrices",
            "pole-aware FP64 repair or certification",
            "final rank64 eigenvector reconstruction",
            "polar correction and Rayleigh values",
        ],
        "decision": (
            "NO_GO_ROOT_FLOOR"
            if roots_floor > budget["merge_break_even_ms"]
            else "ADVANCE_NUMERICAL_SAMPLE"
        ),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    watchdog("finish")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
