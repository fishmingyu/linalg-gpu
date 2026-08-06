"""E718: dependency-correct CUDA bulk-TMA H64 replay microbenchmark.

The production n1024 sparse-WY replay applies 528 overlapping 64-row
operators in place.  This research-only prototype measures an interior chain
from one window.  Each step performs

    async bulk load -> H64 TF32 WMMA -> async bulk store -> full store wait

before loading the next 32-row-overlapping tile.  It intentionally uses linear
bulk copies (64 row transactions for Q) rather than a tensor-map descriptor;
that makes the store-completion dependency explicit and provides a conservative
feasibility screen before investing in CUtensorMap plumbing.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "56d79669d74d79fc68c9a26cfbabae474ac06c9e1f68121b1fe7f0787a5f6653"
RESULT_PATH = ROOT / "results/e718_b200_tma_store_wait_h64.json"
KERNEL_NAME = "e718_b200_bulk_tma_store_wait_h64"
DECLARED_SEED = 770002
EFFECTIVE_SEED = benchmark_input_seed(DECLARED_SEED)
WINDOW_ID = 16
FIRST_BLOCK = 0
STEP_COUNTS = (1, 2, 4, 8, 16)
REPEATS = 16
BLOCK_THREADS = 256
SHARED_BYTES = (3 * 64 * 64 * 4) + 16


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def foreign_processes(uuid: str) -> list[list[str]]:
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [value.strip() for value in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1] == uuid
            and int(fields[0]) != os.getpid()
        ):
            rows.append(fields)
    return rows


def exact_mask(data: torch.Tensor) -> torch.Tensor:
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def common_band(exact: torch.Tensor):
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    native_input = exact[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=False,
        symmetric_update=True,
    )
    return torch.cat((reduced, native_input), dim=0), native


@torch.no_grad()
def prepare_replay_input(data: torch.Tensor):
    exact = data[exact_mask(data)].contiguous()
    band, native = common_band(exact)
    tridiagonal, reflectors = sub._e549_band32_to_tridiagonal_n1024(band)
    vectors, values = sub._e549_tridiag_solve1024(tridiagonal)
    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("high")
        for _ in range(2):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
    finally:
        torch.set_float32_matmul_precision(previous)
    operators = torch.empty(
        (exact.shape[0], 32, 32, 64, 64),
        device=data.device,
        dtype=torch.float32,
    )
    sub._e549_build_band32_sparse_wy1024[
        (exact.shape[0], sub._E549_ACTIVE_SPARSE_WY_OPERATORS)
    ](reflectors, operators, num_warps=2, num_stages=1)
    return exact, band, native, vectors, values, reflectors, operators


@triton.jit
def _reference_h64_chain(
    q,
    operators,
    steps: tl.constexpr,
    window_id: tl.constexpr,
    first_block: tl.constexpr,
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    local_row = tl.arange(0, 64)
    local_col = tl.arange(0, 64)
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    columns = column_tile * 64 + local_col
    q_base = batch * 1024 * 1024
    high_column = 1021 - window_id * 32
    for offset in tl.static_range(0, steps):
        spatial_block = first_block + offset
        union_start = high_column - 30 + spatial_block * 32
        operator_base = (
            (batch * 32 + window_id) * 32 + spatial_block
        ) * 64 * 64
        operator = tl.load(
            operators
            + operator_base
            + operator_row * 64
            + operator_col
        )
        rows = union_start + local_row
        tile = tl.load(
            q + q_base + rows[:, None] * 1024 + columns[None, :]
        )
        tile = tl.dot(operator, tile, input_precision="tf32")
        tl.store(
            q + q_base + rows[:, None] * 1024 + columns[None, :],
            tile,
        )


CUDA_SOURCE = r'''
#include <cuda_runtime.h>
#include <cuda/ptx>
#include <mma.h>

using namespace nvcuda;

constexpr int N = 1024;
constexpr int H = 64;
constexpr int TILE_BYTES = H * H * sizeof(float);

extern "C" __global__ __launch_bounds__(256, 1)
void e718_b200_bulk_tma_store_wait_h64(
    float* q,
    const float* operators,
    int batch_count,
    int window_id,
    int first_block,
    int steps,
    int compute_operator) {
  extern __shared__ __align__(16) unsigned char raw[];
  float* op = reinterpret_cast<float*>(raw);
  float* tile = op + H * H;
  float* result = tile + H * H;
  auto* ready = reinterpret_cast<cuda::std::uint64_t*>(result + H * H);

  const int batch = blockIdx.x >> 4;
  const int column_tile = blockIdx.x & 15;
  if (batch >= batch_count) return;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int first_column = column_tile * H;
  const long long q_base = (long long)batch * N * N;

  if (tid == 0) cuda::ptx::mbarrier_init(ready, 1u);
  __syncthreads();
  asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");

  const int high_column = 1021 - window_id * 32;
  for (int step = 0; step < steps; ++step) {
    const int spatial_block = first_block + step;
    const int union_start = high_column - 30 + spatial_block * 32;
    const long long operator_base =
        ((long long)batch * 32 * 32
         + (long long)window_id * 32
         + spatial_block) * H * H;

    if (tid == 0) {
      cuda::ptx::mbarrier_arrive_expect_tx(
          cuda::ptx::sem_relaxed,
          cuda::ptx::scope_cta,
          cuda::ptx::space_shared,
          ready,
          2u * TILE_BYTES);
      cuda::ptx::cp_async_bulk(
          cuda::ptx::space_shared,
          cuda::ptx::space_global,
          op,
          operators + operator_base,
          (cuda::std::uint32_t)TILE_BYTES,
          ready);
      #pragma unroll
      for (int row = 0; row < H; ++row) {
        cuda::ptx::cp_async_bulk(
            cuda::ptx::space_shared,
            cuda::ptx::space_global,
            tile + row * H,
            q + q_base + (long long)(union_start + row) * N + first_column,
            (cuda::std::uint32_t)(H * sizeof(float)),
            ready);
      }
      const cuda::std::uint32_t phase = step & 1;
      while (!cuda::ptx::mbarrier_try_wait_parity(
          cuda::ptx::sem_acquire,
          cuda::ptx::scope_cta,
          ready,
          phase,
          1000000u)) {}
    }
    __syncthreads();

    if (compute_operator) {
      // Eight warps own the sixteen 16x16 output fragments in two waves.
      for (int output_tile = warp; output_tile < 16; output_tile += 8) {
        const int tile_row = output_tile >> 2;
        const int tile_col = output_tile & 3;
        wmma::fragment<wmma::matrix_a, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, 16, 16, 8,
                       wmma::precision::tf32, wmma::row_major> b_frag;
        wmma::fragment<wmma::accumulator, 16, 16, 8, float> c_frag;
        wmma::fill_fragment(c_frag, 0.0f);
        #pragma unroll
        for (int k = 0; k < H; k += 8) {
          wmma::load_matrix_sync(
              a_frag, op + tile_row * 16 * H + k, H);
          wmma::load_matrix_sync(
              b_frag, tile + k * H + tile_col * 16, H);
          wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        wmma::store_matrix_sync(
            result + tile_row * 16 * H + tile_col * 16,
            c_frag,
            H,
            wmma::mem_row_major);
      }
    } else {
      for (int element = tid; element < H * H; element += blockDim.x)
        result[element] = tile[element];
    }
    __syncthreads();

    // Generic WMMA stores must be published to the async proxy.  A full
    // bulk-group wait (not wait_group.read) then orders the overlapping
    // global store before the next step's global load.
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    if (tid == 0) {
      #pragma unroll
      for (int row = 0; row < H; ++row) {
        cuda::ptx::cp_async_bulk(
            cuda::ptx::space_global,
            cuda::ptx::space_shared,
            q + q_base + (long long)(union_start + row) * N + first_column,
            result + row * H,
            (cuda::std::uint32_t)(H * sizeof(float)));
      }
      cuda::ptx::cp_async_bulk_commit_group();
      cuda::ptx::cp_async_bulk_wait_group(cuda::ptx::n32_t<0>{});
    }
    __syncthreads();
  }
  if (tid == 0) cuda::ptx::mbarrier_inval(ready);
}
'''


@functools.cache
def cuda_kernel():
    image = sub._fast_nvrtc_compile(CUDA_SOURCE, KERNEL_NAME)
    return sub.CUDAKernel(image, KERNEL_NAME)


@torch.no_grad()
def cuda_chain(
    vectors: torch.Tensor,
    operators: torch.Tensor,
    steps: int,
    compute_operator: bool = True,
):
    output = vectors.clone()
    cuda_kernel().launch(
        (vectors.shape[0] * 16, 1, 1),
        (BLOCK_THREADS, 1, 1),
        (
            output,
            operators,
            vectors.shape[0],
            WINDOW_ID,
            FIRST_BLOCK,
            steps,
            int(compute_operator),
        ),
        shared_mem=SHARED_BYTES,
    )
    return output


@torch.no_grad()
def triton_chain(
    vectors: torch.Tensor,
    operators: torch.Tensor,
    steps: int,
):
    output = vectors.clone()
    _reference_h64_chain[(vectors.shape[0], 16)](
        output,
        operators,
        steps=steps,
        window_id=WINDOW_ID,
        first_block=FIRST_BLOCK,
        num_warps=2,
        num_stages=1,
    )
    return output


def timed(function, repeats: int = REPEATS, warmup: int = 3):
    for _ in range(warmup):
        output = function()
        del output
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
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {
        "median_ms": statistics.median(samples),
        "mean_ms": statistics.mean(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
    }


def linear_projection(step_rows: dict[str, dict], key: str):
    # Least-squares fit over 4/8/16 steps.  The intercept captures clone and
    # launch costs; the slope is the serialized per-operator cost per CTA.
    xs = [4.0, 8.0, 16.0]
    ys = [step_rows[str(int(x))][key]["median_ms"] for x in xs]
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    slope = sum(
        (x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)
    ) / sum((x - mean_x) ** 2 for x in xs)
    intercept = mean_y - slope * mean_x
    return {
        "fit_steps": xs,
        "fit_medians_ms": ys,
        "intercept_ms": intercept,
        "slope_ms_per_operator": slope,
        "projected_528_operator_ms": intercept + 528.0 * slope,
        "amortized_16step_projection_ms": (
            step_rows["16"][key]["median_ms"] / 16.0 * 528.0
        ),
    }


@torch.no_grad()
def main() -> None:
    assert_hash("start")
    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    if current_stream != default_stream:
        raise RuntimeError("prototype must use the default CUDA stream")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    actual = generate_input(60, 1024, 2, EFFECTIVE_SEED, "mixed")
    actual_output = sub.custom_kernel(actual)
    actual_check = check_implementation(actual, actual_output)
    actual_finite = all(torch.isfinite(item).all().item() for item in actual_output)
    del actual_output

    (
        exact,
        band,
        native,
        vectors,
        values,
        reflectors,
        operators,
    ) = prepare_replay_input(actual)

    # Compile before any timing and confirm the expected CUDA path is legal.
    compiled = cuda_kernel()
    del compiled
    step_rows = {}
    stable_repeats = []
    for steps in STEP_COUNTS:
        reference = triton_chain(vectors, operators, steps)
        candidate = cuda_chain(vectors, operators, steps)
        candidate_second = cuda_chain(vectors, operators, steps)
        torch.cuda.synchronize()
        difference = (candidate - reference).abs()
        repeat_difference = (candidate_second - candidate).abs()
        correctness = {
            "candidate_finite": bool(torch.isfinite(candidate).all().item()),
            "reference_finite": bool(torch.isfinite(reference).all().item()),
            "max_abs_difference": float(difference.amax().item()),
            "mean_abs_difference": float(difference.mean().item()),
            "repeat_max_abs_difference": float(repeat_difference.amax().item()),
        }
        stable_repeats.append(correctness["repeat_max_abs_difference"] == 0.0)
        del reference, candidate, candidate_second, difference, repeat_difference
        row = {
            "correctness": correctness,
            "cuda_bulk_tma": timed(
                lambda steps=steps: cuda_chain(vectors, operators, steps)
            ),
            "cuda_bulk_sync_copy_floor": timed(
                lambda steps=steps: cuda_chain(
                    vectors, operators, steps, compute_operator=False
                )
            ),
            "triton_reference": timed(
                lambda steps=steps: triton_chain(vectors, operators, steps)
            ),
        }
        step_rows[str(steps)] = row
        print(f"steps={steps} {row}", flush=True)

    # Current exact31 component timings on the same source-locked input.
    operator_workspace = torch.empty_like(operators)

    def build_only():
        sub._e549_build_band32_sparse_wy1024[
            (exact.shape[0], sub._E549_ACTIVE_SPARSE_WY_OPERATORS)
        ](reflectors, operator_workspace, num_warps=2, num_stages=1)
        return operator_workspace

    def production_prebuilt():
        output = vectors.clone()
        sub._e549_band32_sparse_wy1024_replay[(exact.shape[0], 16)](
            output,
            operators,
            block_cols=64,
            num_warps=2,
            num_stages=1,
        )
        return output

    builder_timing = timed(build_only)
    production_replay = timed(production_prebuilt)
    production_total = timed(
        lambda: sub._e549_sparse_wy1024_replay(vectors, reflectors)
    )

    cuda_projection = linear_projection(step_rows, "cuda_bulk_tma")
    cuda_sync_floor_projection = linear_projection(
        step_rows, "cuda_bulk_sync_copy_floor"
    )
    triton_projection = linear_projection(step_rows, "triton_reference")
    projected_candidate_total = (
        builder_timing["median_ms"]
        + cuda_projection["projected_528_operator_ms"]
    )
    current_components = production_total["median_ms"]
    hard_replay_gate_ms = max(
        0.0, current_components - 1.0 - builder_timing["median_ms"]
    )
    all_finite = all(
        row["correctness"]["candidate_finite"]
        for row in step_rows.values()
    )
    max_difference = max(
        row["correctness"]["max_abs_difference"]
        for row in step_rows.values()
    )
    dependency_correct = all(stable_repeats) and all_finite
    gate = {
        "current_builder_plus_replay_ms": current_components,
        "required_stage_saving_ms": 1.0,
        "hard_replay_projection_gate_ms": hard_replay_gate_ms,
        "cuda_projected_replay_ms": cuda_projection["projected_528_operator_ms"],
        "cuda_sync_copy_floor_projected_ms": (
            cuda_sync_floor_projection["projected_528_operator_ms"]
        ),
        "cuda_projected_builder_plus_replay_ms": projected_candidate_total,
        "dependency_correct_deterministic": dependency_correct,
        "maximum_slice_difference_vs_triton": max_difference,
        "passes": (
            dependency_correct
            and max_difference < 2.0e-2
            and cuda_projection["projected_528_operator_ms"]
            <= hard_replay_gate_ms
        ),
    }

    result = {
        "experiment": "E718 B200 CUDA bulk-TMA store-wait H64 microbenchmark",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_stream_verified": True,
            "foreign_processes": foreign,
            "shared_bytes": SHARED_BYTES,
        },
        "actual_input": {
            "declared_seed": DECLARED_SEED,
            "effective_seed": EFFECTIVE_SEED,
            "checker": list(actual_check),
            "finite": actual_finite,
            "exact_count": int(exact.shape[0]),
            "dense_reduced_count": int((~native).sum().item()),
            "native_band_count": int(native.sum().item()),
        },
        "prototype": {
            "kernel": KERNEL_NAME,
            "window_id": WINDOW_ID,
            "first_block": FIRST_BLOCK,
            "step_counts": list(STEP_COUNTS),
            "programs": int(exact.shape[0] * 16),
            "threads": BLOCK_THREADS,
            "operator_shape": [64, 64],
            "q_tile_shape": [64, 64],
            "load_mode": "linear cp.async.bulk global->shared with CTA mbarrier",
            "operator_mode": "eight-warp TF32 WMMA",
            "store_mode": "linear cp.async.bulk shared->global bulk group",
            "ordering": (
                "fence.proxy.async.shared::cta; commit_group; "
                "cp.async.bulk.wait_group 0; CTA barrier; next overlapping load"
            ),
            "overlap_rows_between_steps": 32,
            "full_replay_operator_count": 528,
        },
        "steps": step_rows,
        "projection": {
            "cuda_bulk_tma": cuda_projection,
            "cuda_bulk_sync_copy_floor": cuda_sync_floor_projection,
            "triton_reference": triton_projection,
        },
        "current_exact31": {
            "builder": builder_timing,
            "prebuilt_replay_including_clone": production_replay,
            "builder_clone_replay_total": production_total,
        },
        "hard_gate": gate,
        "decision": (
            "CONTINUE_TO_FULL_REPLAY"
            if gate["passes"]
            else "HARD_NO_GO_LINEAR_BULK_TMA_H64"
        ),
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
