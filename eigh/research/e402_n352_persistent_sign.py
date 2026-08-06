"""Research-only persistent CUDA matrix-sign experiment for n=352.

This file deliberately does not modify submission.py.  It builds a family of
CUDA cluster kernels, temporarily patches ``_e202_n352_symmetric_sign`` for
parent measurements, and emits JSON under results/e402_* when requested.

The production Triton path launches one symmetric square and one symmetric
X*X^2 Newton update per iteration.  The candidate retains the same FP16 state
and FP32 tensor-core accumulation, but performs every iteration inside one
cluster launch.  Only the 253 upper 16x16 tiles are evaluated and mirrored.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from pathlib import Path
from typing import Callable, Iterator

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
N = 352
WARPS = 8
THREADS = 32 * WARPS


def _source(cluster: int) -> tuple[str, str]:
    name = f"e402_n352_persistent_sign_cluster{cluster}"
    source = r'''
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>

namespace wmma = nvcuda::wmma;

constexpr int N = 352;
constexpr int BLOCK = 16;
constexpr int NT = 22;
constexpr int TRI_TILES = NT * (NT + 1) / 2;
constexpr int WARPS = 8;
constexpr int CLUSTER = @CLUSTER@;

__device__ __forceinline__ void cluster_sync_e402() {
  // The cluster-scoped fence publishes the just-written FP16 state before
  // another block starts the next matrix product.
  asm volatile("fence.acq_rel.cluster;" ::: "memory");
  asm volatile("barrier.cluster.arrive.relaxed.aligned;");
  asm volatile("barrier.cluster.wait.acquire.aligned;");
}

__device__ __forceinline__ void triangular_tile(
    int tile, int &tile_row, int &tile_col) {
  tile_row = 0;
  int length = NT;
  #pragma unroll
  for (int row = 0; row < NT - 1; ++row) {
    if (tile >= length) {
      tile -= length;
      ++tile_row;
      --length;
    }
  }
  tile_col = tile_row + tile;
}

template <bool UPDATE>
__device__ __forceinline__ void product_stage_e402(
    const half* __restrict__ left_matrix,
    const half* __restrict__ right_matrix,
    half* __restrict__ output,
    int matrix,
    int cluster_rank,
    float* __restrict__ warp_tile) {
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const long long base = (long long)matrix * N * N;

  // Assign exact upper 16x16 tiles directly to warps.  A 64x64 CTA-staged
  // variant reduced global loads but was much slower because each output tile
  // required 44 block barriers; direct WMMA loads are the stronger baseline.
  for (int tile = cluster_rank * WARPS + warp;
       tile < TRI_TILES; tile += CLUSTER * WARPS) {
    int tile_row, tile_col;
    triangular_tile(tile, tile_row, tile_col);
    const int row = tile_row * 16;
    const int col = tile_col * 16;

    wmma::fragment<wmma::matrix_a, 16, 16, 16,
                   half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16,
                   half, wmma::row_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    #pragma unroll 1
    for (int k = 0; k < N; k += 16) {
      wmma::load_matrix_sync(a, left_matrix + base + row * N + k, N);
      wmma::load_matrix_sync(b, right_matrix + base + k * N + col, N);
      wmma::mma_sync(acc, a, b, acc);
    }
    float* local = warp_tile + warp * 16 * 16;
    wmma::store_matrix_sync(local, acc, 16, wmma::mem_row_major);
    __syncwarp();

    for (int index = lane; index < 16 * 16; index += 32) {
      const int local_row = index >> 4;
      const int local_col = index & 15;
      const int global_row = row + local_row;
      const int global_col = col + local_col;
      if (tile_row != tile_col || local_col >= local_row) {
        float value = local[index];
        if (tile_row == tile_col)
          value = 0.5f * (value + local[local_col * 16 + local_row]);
        if (UPDATE) {
          const long long old_offset =
              base + (long long)global_row * N + global_col;
          value = 1.5f * __half2float(left_matrix[old_offset])
                - 0.5f * value;
        }
        const half stored = __float2half_rn(value);
        output[base + (long long)global_row * N + global_col] = stored;
        output[base + (long long)global_col * N + global_row] = stored;
      }
    }
    __syncwarp();
  }
}

extern "C" __global__ __cluster_dims__(@CLUSTER@, 1, 1)
__launch_bounds__(256, 1)
void @NAME@(
    half* __restrict__ state0,
    half* __restrict__ square,
    half* __restrict__ state1,
    int batch,
    int steps) {
  const int cluster_rank = blockIdx.x % CLUSTER;
  const int matrix = blockIdx.x / CLUSTER;
  if (matrix >= batch) return;
  __shared__ __align__(32) float warp_tile[WARPS * 16 * 16];

  for (int iteration = 0; iteration < steps; ++iteration) {
    half* source = (iteration & 1) ? state1 : state0;
    half* destination = (iteration & 1) ? state0 : state1;
    product_stage_e402<false>(
        source, source, square, matrix, cluster_rank, warp_tile);
    cluster_sync_e402();
    product_stage_e402<true>(
        source, square, destination, matrix, cluster_rank, warp_tile);
    cluster_sync_e402();
  }
}
'''
    return (
        name,
        source.replace("@CLUSTER@", str(cluster)).replace("@NAME@", name),
    )


def make_kernel(cluster: int):
    name, source = _source(cluster)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def make_sign(kernel, cluster: int):
    @torch.no_grad()
    def persistent_sign(sign: torch.Tensor, steps: int) -> torch.Tensor:
        if sign.dtype != torch.float16 or sign.shape[-2:] != (N, N):
            raise ValueError("e402 is specialized for FP16 [...,352,352] state")
        square = torch.empty_like(sign)
        buffer = torch.empty_like(sign)
        kernel.launch(
            (sign.shape[0] * cluster, 1, 1),
            (THREADS, 1, 1),
            (sign, square, buffer, sign.shape[0], steps),
        )
        return sign if steps % 2 == 0 else buffer

    return persistent_sign


def _events(call: Callable[[], object], repeats: int) -> list[float]:
    result: list[float] = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        call()
        end.record()
        end.synchronize()
        result.append(begin.elapsed_time(end))
    return result


def _dense_sign_input(batch: int, declared_seed: int) -> torch.Tensor:
    matrix = generate_input(
        batch, N, 1, benchmark_input_seed(declared_seed), "dense"
    )
    _, lower, upper = sub._e096_fused_lanczos3(matrix)
    center = matrix.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    eye = torch.eye(N, device=matrix.device).expand(batch, -1, -1)
    return ((matrix - center[:, None, None] * eye) / radius[:, None, None]).half()


@contextlib.contextmanager
def _patched_sign(candidate) -> Iterator[None]:
    original = sub._e202_n352_symmetric_sign
    sub._e202_n352_symmetric_sign = candidate
    try:
        yield
    finally:
        sub._e202_n352_symmetric_sign = original


def _parent_call(matrix: torch.Tensor, candidate=None):
    if candidate is None:
        return sub.custom_kernel(matrix)
    with _patched_sign(candidate):
        return sub.custom_kernel(matrix)


def scan_clusters(clusters: list[int], repeats: int) -> dict[str, object]:
    sign7 = _dense_sign_input(40, 123456)
    # Performance is data independent; batch=60/26 steps reproduces the
    # projected geometric sign loop's launch shape without paying for its
    # expensive 1024-to-352 range construction during a cluster sweep.
    sign26 = _dense_sign_input(60, 780007)
    baseline7 = _events(
        lambda: sub._e202_n352_symmetric_sign(sign7.clone(), 7), repeats
    )
    baseline26 = _events(
        lambda: sub._e202_n352_symmetric_sign(sign26.clone(), 26), repeats
    )
    records: dict[str, object] = {
        "baseline": {
            "steps7_ms": baseline7,
            "steps7_median_ms": statistics.median(baseline7),
            "steps26_ms": baseline26,
            "steps26_median_ms": statistics.median(baseline26),
        },
        "clusters": {},
    }
    reference7 = sub._e202_n352_symmetric_sign(sign7.clone(), 7)
    reference26 = sub._e202_n352_symmetric_sign(sign26.clone(), 26)
    for cluster in clusters:
        kernel = make_kernel(cluster)
        candidate = make_sign(kernel, cluster)
        # Compile/initialize all lazy driver state before collecting samples.
        candidate(sign7.clone(), 7)
        candidate(sign26.clone(), 26)
        torch.cuda.synchronize()
        sample7 = _events(lambda: candidate(sign7.clone(), 7), repeats)
        sample26 = _events(lambda: candidate(sign26.clone(), 26), repeats)
        output7 = candidate(sign7.clone(), 7)
        output26 = candidate(sign26.clone(), 26)
        torch.cuda.synchronize()
        records["clusters"][str(cluster)] = {
            "steps7_ms": sample7,
            "steps7_median_ms": statistics.median(sample7),
            "steps7_max_abs_vs_triton": float(
                (output7 - reference7).abs().max().item()
            ),
            "steps7_mean_abs_vs_triton": float(
                (output7 - reference7).abs().mean().item()
            ),
            "steps26_ms": sample26,
            "steps26_median_ms": statistics.median(sample26),
            "steps26_max_abs_vs_triton": float(
                (output26 - reference26).abs().max().item()
            ),
            "steps26_mean_abs_vs_triton": float(
                (output26 - reference26).abs().mean().item()
            ),
            "finite": bool(
                torch.isfinite(output7).all().item()
                and torch.isfinite(output26).all().item()
            ),
        }
        print(f"cluster={cluster} {records['clusters'][str(cluster)]}", flush=True)
    return records


def evaluate_parents(cluster: int, repeats: int) -> dict[str, object]:
    kernel = make_kernel(cluster)
    candidate = make_sign(kernel, cluster)
    cases = [
        ("n352_benchmark", 40, N, 1, 123456, "dense"),
        ("n352_test", 40, N, 1, 1200, "dense"),
        (
            "geometric1024",
            60,
            1024,
            0,
            780007,
            "lapack_dense_geometric_spectrum",
        ),
    ]
    records: dict[str, object] = {}
    for label, batch, n, cond, declared_seed, case in cases:
        matrix = generate_input(
            batch,
            n,
            cond,
            benchmark_input_seed(declared_seed),
            case,
        )
        _parent_call(matrix)
        _parent_call(matrix, candidate)
        torch.cuda.synchronize()
        samples = {"baseline": [], "candidate": []}
        output = None
        for repeat in range(repeats):
            order = ("baseline", "candidate") if repeat % 2 == 0 else (
                "candidate",
                "baseline",
            )
            for name in order:
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                begin.record()
                output = _parent_call(
                    matrix, candidate if name == "candidate" else None
                )
                end.record()
                end.synchronize()
                samples[name].append(begin.elapsed_time(end))
        output = _parent_call(matrix, candidate)
        good, message = check_implementation(matrix, output)
        baseline_median = statistics.median(samples["baseline"])
        candidate_median = statistics.median(samples["candidate"])
        records[label] = {
            "baseline_ms": samples["baseline"],
            "candidate_ms": samples["candidate"],
            "baseline_median_ms": baseline_median,
            "candidate_median_ms": candidate_median,
            "delta_median_ms": candidate_median - baseline_median,
            "speedup": baseline_median / candidate_median,
            "correct": good,
            "check": message,
        }
        print(label, records[label], flush=True)
    return records


def fuzz_n352(cluster: int, seeds: list[int]) -> dict[str, object]:
    kernel = make_kernel(cluster)
    candidate = make_sign(kernel, cluster)
    records: dict[str, object] = {}
    for declared_seed in seeds:
        matrix = generate_input(
            40, N, 1, benchmark_input_seed(declared_seed), "dense"
        )
        output = _parent_call(matrix, candidate)
        good, message = check_implementation(matrix, output)
        records[str(declared_seed)] = {"correct": good, "check": message}
        print(declared_seed, good, message, flush=True)
    return records


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("scan", "parents", "fuzz", "all"), default="scan"
    )
    parser.add_argument("--cluster", type=int, default=8)
    parser.add_argument("--clusters", type=int, nargs="+", default=[4, 7, 8])
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "e402_n352_persistent_sign.json",
    )
    args = parser.parse_args()
    result: dict[str, object] = {
        "device": torch.cuda.get_device_name(),
        "cluster": args.cluster,
    }
    if args.mode in ("scan", "all"):
        result["scan"] = scan_clusters(args.clusters, args.repeats)
    if args.mode in ("parents", "all"):
        result["parents"] = evaluate_parents(args.cluster, args.repeats)
    if args.mode in ("fuzz", "all"):
        result["fuzz_n352"] = fuzz_n352(
            args.cluster,
            [1200, 123456, 131375, 246913, 770046, 99173],
        )
    _write(args.output, result)
    print(f"wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
