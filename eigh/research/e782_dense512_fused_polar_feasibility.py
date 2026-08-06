"""E782: Blackwell cluster/DSM/tcgen05 feasibility for dense512 Newton.

Research only.  This is deliberately not a Triton retile.  It audits the
minimum dataflow needed to compute

    Q @ (1.5 I - 0.5 Q.T @ Q)

without materializing the full Gram in global memory.  A cluster16 geometry
stores one 128x128 Q tile and one 128x128 Gram tile per CTA.  The script runs
an optimistic CUDA DSM traffic skeleton (all required remote reads and cluster
barriers, but no GEMM arithmetic) and a real tcgen05 64x64x32 amortized tile
from BW410.  Those measurements form a lower-bound feasibility gate before a
full numerical kernel is attempted.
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


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import bw410_tcgen05_feasibility as bw410
from utils import clear_l2_cache


EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 1029
OUTPUT = ROOT / "results/e782_dense512_fused_polar_feasibility.json"
REPORT = ROOT / "results/e782_dense512_fused_polar_feasibility.md"
LOG = ROOT / "results/e782_dense512_fused_polar_feasibility.log"

BATCH = 640
N = 512
CLUSTER = 16
TILE = 128
TILES = N // TILE
THREADS = 256
TILE_ELEMENTS = TILE * TILE
PERSISTENT_SHARED_BYTES = 2 * TILE_ELEMENTS * 4
TCGEN_STAGING_BYTES = 2 * TILE * 64 * 4
FULL_SHARED_BYTES = PERSISTENT_SHARED_BYTES + TCGEN_STAGING_BYTES
DSM_NAME = "e782_cluster16_dsm_polar_traffic_floor"
TCGEN_BATCH = 2560
TCGEN_REPEATS = 16
PARENT_GATE_MS = 0.50


DSM_SOURCE = rf'''
#include <cuda_runtime.h>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

constexpr int N = {N};
constexpr int TILE = {TILE};
constexpr int TILES = {TILES};
constexpr int CLUSTER = {CLUSTER};
constexpr int TILE_ELEMENTS = TILE * TILE;

extern "C" __global__ __cluster_dims__(16, 1, 1)
__launch_bounds__(256, 1)
void {DSM_NAME}(
    const float* __restrict__ input,
    float* __restrict__ output,
    int batch) {{
  cg::cluster_group cluster = cg::this_cluster();
  const int rank = cluster.block_rank();
  const int matrix = blockIdx.x / CLUSTER;
  const int tid = threadIdx.x;
  if (matrix >= batch) return;
  const int tile_row = rank / TILES;
  const int tile_col = rank - tile_row * TILES;

  extern __shared__ __align__(32) unsigned char storage[];
  float* q = reinterpret_cast<float*>(storage);
  float* gram = q + TILE_ELEMENTS;
  const float* matrix_input = input + (long long)matrix * N * N;
  float* matrix_output = output + (long long)matrix * N * N;

  // Exactly one global load of every Q element across the cluster.
  for (int index = tid; index < TILE_ELEMENTS; index += blockDim.x) {{
    const int row = index / TILE;
    const int column = index - row * TILE;
    q[index] = matrix_input[
        (long long)(tile_row * TILE + row) * N
        + tile_col * TILE + column];
  }}
  cluster.sync();

  // Optimistic phase-1 traffic floor for G[k,j] = sum_r Q[r,k].T Q[r,j].
  // Every output element touches the same number of remote DSM tiles as the
  // real GEMM, but performs only additions.  Any numerical implementation
  // must cost at least this much plus tcgen05 arithmetic and operand staging.
  const int gram_k = tile_row;
  const int gram_j = tile_col;
  for (int index = tid; index < TILE_ELEMENTS; index += blockDim.x) {{
    float total = 0.0f;
    #pragma unroll
    for (int r = 0; r < TILES; ++r) {{
      const float* left = cluster.map_shared_rank(q, r * TILES + gram_k);
      const float* right = cluster.map_shared_rank(q, r * TILES + gram_j);
      total += left[index] + right[index];
    }}
    gram[index] = total;
  }}
  cluster.sync();

  // Optimistic phase-2 traffic floor for O[i,j] = sum_k Q[i,k] G[k,j].
  // The final global write is the only output traffic in the fused design.
  for (int index = tid; index < TILE_ELEMENTS; index += blockDim.x) {{
    float total = 0.0f;
    #pragma unroll
    for (int k = 0; k < TILES; ++k) {{
      const float* left = cluster.map_shared_rank(q, tile_row * TILES + k);
      const float* right = cluster.map_shared_rank(gram, k * TILES + tile_col);
      total += left[index] + right[index];
    }}
    const int row = index / TILE;
    const int column = index - row * TILE;
    matrix_output[(long long)(tile_row * TILE + row) * N
                  + tile_col * TILE + column] = total;
  }}
  cluster.sync();
}}
'''


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str):
    actual = source_hash()
    if actual != EXPECTED_HASH:
        raise RuntimeError(
            f"source drift at {stage}: expected {EXPECTED_HASH}, got {actual}"
        )


def environment(stage: str):
    watchdog(stage)
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream: {current} != {default}")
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
    foreign = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append({"pid": int(fields[0]), "memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign GPU process at {stage}: {foreign}")
    return {
        "stage": stage,
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "sm_count": props.multi_processor_count,
        "shared_memory_per_sm": props.shared_memory_per_multiprocessor,
        "current_stream": current,
        "default_stream": default,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
    }


@functools.cache
def dsm_kernel():
    kernel = sub.CUDAKernel(
        sub._fast_nvrtc_compile(DSM_SOURCE, DSM_NAME), DSM_NAME
    )
    # CU_FUNC_ATTRIBUTE_NON_PORTABLE_CLUSTER_SIZE_ALLOWED.
    kernel.set_attribute(14, 1)
    return kernel


@torch.no_grad()
def dsm_floor(matrix: torch.Tensor, output: torch.Tensor):
    dsm_kernel().launch(
        (matrix.shape[0] * CLUSTER, 1, 1),
        (THREADS, 1, 1),
        (matrix, output, matrix.shape[0]),
        shared_mem=PERSISTENT_SHARED_BYTES,
    )
    return output


@torch.no_grad()
def capture_pre_newton(matrix: torch.Tensor):
    captured = {}
    original = sub._e159_dense512_merge

    def wrapper(*args, **kwargs):
        output = original(*args, **kwargs)
        captured["q"] = output[0].detach().clone()
        return output

    sub._e159_dense512_merge = wrapper
    try:
        output = sub.custom_kernel(matrix)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e159_dense512_merge = original
    if "q" not in captured:
        raise RuntimeError("dense512 merge was not captured")
    return captured["q"]


@torch.no_grad()
def production_newton(q: torch.Tensor):
    gram = q.mT @ q
    gram.mul_(-0.5)
    gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
    return q @ gram


@torch.no_grad()
def gram_only(q: torch.Tensor):
    return q.mT @ q


@torch.no_grad()
def apply_only(q: torch.Tensor, gram: torch.Tensor):
    return q @ gram


def elapsed(function, *, cold: bool):
    if cold:
        clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def timing(function, repeats=12):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    warm = [elapsed(function, cold=False) for _ in range(repeats)]
    cold = [elapsed(function, cold=True) for _ in range(repeats)]
    return {
        "warm_median_ms": statistics.median(warm),
        "cold_median_ms": statistics.median(cold),
        "warm_samples_ms": warm,
        "cold_samples_ms": cold,
    }


def tcgen_assets():
    # One measured program owns a real 64x64 output subtile and accumulates
    # sixteen K=32 products, exactly one K=512 traversal.  A 128x128 CTA tile
    # requires four such output subtiles.  TCGEN_BATCH is one quarter of the
    # 10,240 CTAs in the proposed cluster16 stage, so multiplying the measured
    # latency by sixteen estimates one complete GEMM wave.
    a = torch.randn(
        (TCGEN_REPEATS * TCGEN_BATCH, bw410.M, bw410.K),
        device="cuda",
        dtype=torch.float32,
    )
    b = torch.randn(
        (TCGEN_REPEATS * TCGEN_BATCH, bw410.K, bw410.N),
        device="cuda",
        dtype=torch.float32,
    )
    explicit = torch.empty(
        (TCGEN_BATCH, bw410.M, bw410.N), device="cuda"
    )
    ordinary = torch.empty_like(explicit)
    return a, b, explicit, ordinary


def traffic_ledger():
    q_bytes = BATCH * N * N * 4
    current_per_matrix = 8 * N * N * 4
    fused_per_matrix = 2 * N * N * 4
    dsm_per_matrix = 16 * 1024 * 1024
    return {
        "q_bytes_per_batch": q_bytes,
        "q_mib_per_matrix": N * N * 4 / 2**20,
        "production_global_lower_bound_bytes_per_matrix": current_per_matrix,
        "production_global_lower_bound_gib_per_batch": current_per_matrix * BATCH / 2**30,
        "fused_global_lower_bound_bytes_per_matrix": fused_per_matrix,
        "fused_global_lower_bound_gib_per_batch": fused_per_matrix * BATCH / 2**30,
        "global_bytes_removed_gib_per_batch": (current_per_matrix - fused_per_matrix) * BATCH / 2**30,
        "fused_dsm_operand_reads_bytes_per_matrix": dsm_per_matrix,
        "fused_dsm_operand_reads_gib_per_batch": dsm_per_matrix * BATCH / 2**30,
        "production_breakdown_per_matrix": {
            "gram_read_Q_twice_write_G": 3 * N * N * 4,
            "affine_read_write_G": 2 * N * N * 4,
            "apply_read_Q_read_G_write_output": 3 * N * N * 4,
        },
    }


def geometry_ledger(env):
    return {
        "cluster_ctas": CLUSTER,
        "cluster_grid_per_batch": BATCH,
        "cta_tile": [TILE, TILE],
        "tile_grid": [TILES, TILES],
        "persistent_Q_tile_bytes_per_cta": TILE_ELEMENTS * 4,
        "persistent_Gram_tile_bytes_per_cta": TILE_ELEMENTS * 4,
        "persistent_shared_bytes_per_cta": PERSISTENT_SHARED_BYTES,
        "tcgen_operand_staging_bytes_per_cta_for_K64": TCGEN_STAGING_BYTES,
        "full_shared_bytes_per_cta": FULL_SHARED_BYTES,
        "shared_memory_per_sm": env["shared_memory_per_sm"],
        "fits_one_cta_per_sm": FULL_SHARED_BYTES <= env["shared_memory_per_sm"],
        "fits_two_ctas_per_sm": 2 * FULL_SHARED_BYTES <= env["shared_memory_per_sm"],
        "clusters_concurrent_floor": env["sm_count"] // CLUSTER,
        "batch_cluster_waves_floor": (
            BATCH + env["sm_count"] // CLUSTER - 1
        ) // (env["sm_count"] // CLUSTER),
        "phase_DAG": [
            "each CTA loads one Q[128,128] tile to local shared",
            "cluster.sync",
            "each CTA computes one Gram[128,128] tile from 4 DSM Q tile pairs",
            "cluster.sync",
            "each CTA computes one output[128,128] tile from 4 DSM Q/Gram tile pairs",
            "single global output write",
        ],
        "tcgen_constraint": (
            "tcgen05 operands require local shared descriptors; remote DSM "
            "tiles must be copied into 128x64 local staging slabs before MMA"
        ),
    }


def render_report(result):
    baseline = result["production_newton"]
    dsm = result["dsm_traffic_floor"]
    tcgen = result["tcgen05_real_tile"]
    return "\n".join([
        "# E782 dense512 fused polar feasibility",
        "",
        f"Production SHA256: `{EXPECTED_HASH}` (unchanged). Default stream only.",
        "",
        "## Geometry",
        "",
        "A cluster16 maps the 4x4 grid of 128x128 tiles for one matrix. Each "
        "CTA retains one Q tile and one Gram tile in DSM (128 KiB). A real "
        "tcgen05 implementation additionally needs 64 KiB local staging for "
        "two 128x64 operands, totaling 192 KiB/SM and therefore one CTA/SM.",
        "",
        "The batch requires at least 72 cluster waves on 152 SMs. Remote DSM "
        "cannot be used directly as a tcgen05 shared descriptor, so each K64 "
        "slab must first be copied to local shared memory.",
        "",
        "## Traffic",
        "",
        f"The global-memory lower bound falls from "
        f"{result['traffic']['production_global_lower_bound_gib_per_batch']:.3f} "
        f"GiB to {result['traffic']['fused_global_lower_bound_gib_per_batch']:.3f} "
        "GiB, but the fused design introduces at least "
        f"{result['traffic']['fused_dsm_operand_reads_gib_per_batch']:.3f} GiB "
        "of DSM operand reads.",
        "",
        "## Measurements",
        "",
        f"Production Newton: warm {baseline['warm_median_ms']:.6f} ms, "
        f"cold {baseline['cold_median_ms']:.6f} ms.",
        "",
        f"Optimistic DSM-only floor (no GEMM arithmetic): warm "
        f"{dsm.get('warm_median_ms', float('nan')):.6f} ms, cold "
        f"{dsm.get('cold_median_ms', float('nan')):.6f} ms.",
        "",
        f"Real explicit tcgen05 K512 subtile measurement: warm "
        f"{tcgen.get('explicit_warm_median_ms', float('nan')):.6f} ms for "
        f"batch {TCGEN_BATCH}; scaled two-GEMM compute estimate "
        f"{tcgen.get('scaled_two_gemm_explicit_ms', float('nan')):.6f} ms.",
        "",
        f"Decision: **{result['decision']}**. A full parent candidate is only "
        f"justified if the lower bound leaves at least {PARENT_GATE_MS:.2f} ms.",
        "",
    ])


@torch.no_grad()
def main():
    watchdog("start")
    env = environment("start")
    matrix = generate_input(
        BATCH,
        N,
        2,
        benchmark_input_seed(DECLARED_SEED),
        "dense",
    )
    q = capture_pre_newton(matrix)
    if tuple(q.shape) != (BATCH, N, N):
        raise RuntimeError(q.shape)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        gram = q.mT @ q
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        production = timing(lambda: production_newton(q))
        gram_timing = timing(lambda: gram_only(q))
        apply_timing = timing(lambda: apply_only(q, gram))
    finally:
        torch.set_float32_matmul_precision(previous)

    dsm_output = torch.empty_like(q)
    dsm_record = {}
    try:
        dsm_record = timing(lambda: dsm_floor(q, dsm_output))
        dsm_record["launch"] = "success"
        dsm_record["finite"] = bool(torch.isfinite(dsm_output).all().item())
    except Exception as error:
        torch.cuda.synchronize()
        dsm_record = {"launch": "failed", "error": repr(error)}

    tcgen_record = {}
    try:
        a, b, explicit, ordinary = tcgen_assets()
        explicit_timing = timing(
            lambda: bw410.launch_tcgen05_amortized(
                a, b, explicit, TCGEN_REPEATS
            ),
            repeats=9,
        )
        ordinary_timing = timing(
            lambda: bw410.launch_triton_amortized(
                a, b, ordinary, TCGEN_REPEATS
            ),
            repeats=9,
        )
        scale_one_gemm = (BATCH * CLUSTER / TCGEN_BATCH) * 4.0
        tcgen_record = {
            "launch": "success",
            "measured_batch": TCGEN_BATCH,
            "k32_repeats": TCGEN_REPEATS,
            "explicit": explicit_timing,
            "ordinary_triton": ordinary_timing,
            "ordinary_already_tcgen05": True,
            "scale_to_one_full_gemm": scale_one_gemm,
            "explicit_warm_median_ms": explicit_timing["warm_median_ms"],
            "ordinary_warm_median_ms": ordinary_timing["warm_median_ms"],
            "scaled_one_gemm_explicit_ms": explicit_timing["warm_median_ms"] * scale_one_gemm,
            "scaled_two_gemm_explicit_ms": explicit_timing["warm_median_ms"] * scale_one_gemm * 2.0,
            "scaled_two_gemm_ordinary_ms": ordinary_timing["warm_median_ms"] * scale_one_gemm * 2.0,
            "note": (
                "scaling is optimistic: it omits DSM-to-local staging, two "
                "cluster barriers, affine work, and output movement"
            ),
        }
        del a, b, explicit, ordinary
    except Exception as error:
        torch.cuda.synchronize()
        tcgen_record = {"launch": "failed", "error": repr(error)}

    geometry = geometry_ledger(env)
    traffic = traffic_ledger()
    warm_budget = production["warm_median_ms"] - PARENT_GATE_MS
    cold_budget = production["cold_median_ms"] - PARENT_GATE_MS
    dsm_warm = dsm_record.get("warm_median_ms", float("inf"))
    dsm_cold = dsm_record.get("cold_median_ms", float("inf"))
    explicit_compute = tcgen_record.get(
        "scaled_two_gemm_explicit_ms", float("inf")
    )
    ordinary_compute = tcgen_record.get(
        "scaled_two_gemm_ordinary_ms", float("inf")
    )
    # DSM traffic and tcgen arithmetic overlap imperfectly at best.  max() is
    # the most optimistic possible composition; sum() is the serialized floor.
    optimistic_warm_floor = max(dsm_warm, min(explicit_compute, ordinary_compute))
    serialized_warm_floor = dsm_warm + min(explicit_compute, ordinary_compute)
    feasible = bool(
        dsm_record.get("launch") == "success"
        and tcgen_record.get("launch") == "success"
        and geometry["fits_one_cta_per_sm"]
        and optimistic_warm_floor <= warm_budget
        and dsm_cold <= cold_budget
    )
    decision = "ADVANCE_FULL_STAGE" if feasible else "NO_GO_FULL_STAGE"
    watchdog("finish")
    result = {
        "experiment": "E782 dense512 cluster16 DSM/tcgen05 fused polar feasibility",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "environment": env,
        "traffic": traffic,
        "geometry": geometry,
        "production_newton": production,
        "production_gram_only": gram_timing,
        "production_apply_only": apply_timing,
        "dsm_traffic_floor": dsm_record,
        "tcgen05_real_tile": tcgen_record,
        "feasibility_gate": {
            "required_parent_saving_ms": PARENT_GATE_MS,
            "production_warm_candidate_budget_ms": warm_budget,
            "production_cold_candidate_budget_ms": cold_budget,
            "optimistic_overlap_floor_ms": optimistic_warm_floor,
            "serialized_floor_ms": serialized_warm_floor,
            "passed": feasible,
        },
        "historical_bw410": {
            "source": "results/bw410_tcgen05_feasibility.json",
            "ordinary_tl_dot_already_uses_tcgen05": True,
            "explicit_tcgen_slower_than_ordinary_at_repeats8": "0.113536 vs 0.058624 ms",
            "explicit_tcgen_slower_than_ordinary_at_repeats16": "0.197824 vs 0.091808 ms",
        },
        "decision": decision,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    REPORT.write_text(render_report(result))
    LOG.write_text(json.dumps({
        "decision": decision,
        "production": production,
        "dsm": dsm_record,
        "tcgen": tcgen_record,
        "gate": result["feasibility_gate"],
    }, indent=2) + "\n")
    print("FINAL_RESULT", json.dumps({
        "decision": decision,
        "production": production,
        "dsm": dsm_record,
        "tcgen": tcgen_record,
        "gate": result["feasibility_gate"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
