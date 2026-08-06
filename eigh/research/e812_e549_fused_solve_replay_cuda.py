"""E812: fuse E549 tridiagonal solve ownership with H64 replay.

Research only; ``submission.py`` is never edited.  The production n1024
tridiagonal solve has four 256-thread CTAs per matrix.  Each CTA owns exactly
256 eigenvector columns, but the following replay repartitions them into four
independent 64-column Triton programs.  This CUDA prototype keeps those 256
columns in one CTA's ownership through both phases.  For every 64x64 sparse-WY
operator it loads the operator once and applies it to four column tiles using
TF32 WMMA, eliminating the intermediate clone and three redundant operator
loads.  There is no grid-wide dependency: left transforms are column-local.

The harness snapshots all production callables at import, records start and
finish source hashes, and restores monkey patches after every parent call so
concurrent external source edits cannot leak into the candidate logic.
"""

from __future__ import annotations

from contextlib import contextmanager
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


OUTPUT = ROOT / "results/e812_e549_fused_solve_replay_cuda.json"
REPORT = ROOT / "results/e812_e549_fused_solve_replay_cuda.md"
LOGICAL_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 770002
ROTATION = 5907
STAGE_PAIRS = 16
PARENT_PAIRS = 16

START_HASH = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
ORIGINAL_SOLVE = sub._e549_tridiag_solve1024
ORIGINAL_REPLAY = sub._e549_sparse_wy1024_replay
ORIGINAL_REDUCE = sub._e549_band32_to_tridiagonal_n1024
BUILD_OPERATORS = sub._e549_build_band32_sparse_wy1024
ACTIVE_OPERATORS = int(sub._E549_ACTIVE_SPARSE_WY_OPERATORS)
BASE_SOLVE_SOURCE = str(sub._TRIDIAG_TWISTED512_SOURCE)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def environment() -> dict:
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != LOGICAL_GPU_UUID:
        raise RuntimeError(f"expected physical GPU1, got {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    processes = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    foreign = []
    for line in processes.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU process: {foreign}")
    return {
        "name": props.name,
        "uuid": uuid,
        "sm_count": props.multi_processor_count,
        "current_stream": current,
        "default_stream": default,
        "foreign_processes": foreign,
    }


FUSED_NAME = "e812_e549_tridiag_s42_split4_fused_h64x4"


def fused_source() -> str:
    source = (
        BASE_SOLVE_SOURCE.replace(
            "#include <cuda_runtime.h>",
            "#include <cuda_runtime.h>\n#include <mma.h>",
            1,
        )
        .replace("constexpr int N = 512;", "constexpr int N = 1024;", 1)
        .replace("__launch_bounds__(512, 1)", "__launch_bounds__(256, 1)", 1)
        .replace(
            "for (int step = 0; step < 30; ++step)",
            "for (int step = 0; step < 42; ++step)",
            1,
        )
        .replace("tridiag_twisted512", FUSED_NAME, 1)
    )
    old_signature = """    float* __restrict__ values,
    float* __restrict__ left_workspace) {"""
    new_signature = """    float* __restrict__ values,
    float* __restrict__ left_workspace,
    const float* __restrict__ operators) {"""
    if source.count(old_signature) != 1:
        raise RuntimeError("solve signature anchor changed")
    source = source.replace(old_signature, new_signature, 1)
    old_header = """    const int batch = blockIdx.x;
    const int eigen = threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    diagonal[eigen] = matrix[mb + (long long)eigen * N + eigen];
    off[eigen] = eigen + 1 < N
        ? matrix[mb + (long long)(eigen + 1) * N + eigen] : 0.0f;
    __syncthreads();

    if (eigen == 0) {"""
    new_header = """    constexpr int SHARDS = 4;
    constexpr int EIGEN_PER_SHARD = 256;
    const int batch = blockIdx.x / SHARDS;
    const int shard = blockIdx.x - batch * SHARDS;
    const int eigen = shard * EIGEN_PER_SHARD + threadIdx.x;
    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];
    __shared__ float off[N];
    __shared__ float bounds[2];
    for (int item = threadIdx.x; item < N; item += blockDim.x) {
        diagonal[item] = matrix[mb + (long long)item * N + item];
        off[item] = item + 1 < N
            ? matrix[mb + (long long)(item + 1) * N + item] : 0.0f;
    }
    __syncthreads();

    if (threadIdx.x == 0) {"""
    if source.count(old_header) != 1:
        raise RuntimeError("solve split4 anchor changed")
    source = source.replace(old_header, new_header, 1)

    suffix = r'''

    // Keep this CTA's 256 solved eigenvector columns through replay.  The
    // sparse-WY operators are fixed left transforms, so no other CTA's
    // columns are consumed.  One operator load feeds four 64-column tiles.
    __syncthreads();
    extern __shared__ __align__(32) float replay_storage[];
    float* op = replay_storage;
    float* tile = op + 64 * 64;
    float* transformed = tile + 64 * 64;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;

    using namespace nvcuda;
    for (int window_id = 0; window_id < 32; ++window_id) {
        const int high_column = 1021 - window_id * 32;
        const int low_column = max(0, high_column - 31);
        const int block_limit = (1024 - low_column - 2 + 31) / 32;
        for (int spatial_block = 0; spatial_block < block_limit;
             ++spatial_block) {
            const long long operator_base =
                (((long long)batch * 32 + window_id) * 32
                 + spatial_block) * 64 * 64;
            for (int index = tid; index < 64 * 64; index += blockDim.x)
                op[index] = operators[operator_base + index];
            __syncthreads();

            const int union_start =
                high_column - 30 + spatial_block * 32;
            #pragma unroll
            for (int local_tile = 0; local_tile < 4; ++local_tile) {
                const int first_column =
                    shard * EIGEN_PER_SHARD + local_tile * 64;
                for (int index = tid; index < 64 * 64;
                     index += blockDim.x) {
                    const int local_row = index >> 6;
                    const int local_column = index & 63;
                    const int row = union_start + local_row;
                    tile[index] = (row >= 0 && row < N)
                        ? vectors[mb + (long long)row * N
                                  + first_column + local_column]
                        : 0.0f;
                }
                __syncthreads();

                // Eight warps own sixteen independent 16x16 output tiles.
                for (int output_tile = warp; output_tile < 16;
                     output_tile += 8) {
                    const int tile_row = output_tile >> 2;
                    const int tile_column = output_tile & 3;
                    wmma::fragment<wmma::accumulator, 16, 16, 8, float> c;
                    wmma::fill_fragment(c, 0.0f);
                    #pragma unroll
                    for (int k_tile = 0; k_tile < 8; ++k_tile) {
                        wmma::fragment<
                            wmma::matrix_a, 16, 16, 8,
                            wmma::precision::tf32, wmma::row_major> a;
                        wmma::fragment<
                            wmma::matrix_b, 16, 16, 8,
                            wmma::precision::tf32, wmma::row_major> b;
                        wmma::load_matrix_sync(
                            a,
                            op + tile_row * 16 * 64 + k_tile * 8,
                            64);
                        wmma::load_matrix_sync(
                            b,
                            tile + k_tile * 8 * 64 + tile_column * 16,
                            64);
                        wmma::mma_sync(c, a, b, c);
                    }
                    wmma::store_matrix_sync(
                        transformed
                            + tile_row * 16 * 64 + tile_column * 16,
                        c,
                        64,
                        wmma::mem_row_major);
                }
                __syncthreads();
                for (int index = tid; index < 64 * 64;
                     index += blockDim.x) {
                    const int local_row = index >> 6;
                    const int local_column = index & 63;
                    const int row = union_start + local_row;
                    if (row >= 0 && row < N)
                        vectors[mb + (long long)row * N
                                + first_column + local_column]
                            = transformed[index];
                }
                __syncthreads();
            }
        }
    }
'''
    closing = source.rfind("\n}")
    if closing < 0:
        raise RuntimeError("kernel closing brace not found")
    return source[:closing] + suffix + source[closing:]


@functools.cache
def fused_kernel():
    source = fused_source()
    kernel = sub.CUDAKernel(
        sub._fast_nvrtc_compile(source, FUSED_NAME), FUSED_NAME
    )
    # The solve has 8 KiB of static diagonal/off-diagonal storage in addition
    # to the 48 KiB replay arena.  Opt in explicitly: the generic launcher
    # only checks the dynamic component against 48 KiB, while the driver
    # applies the legacy threshold to static+dynamic total allocation.
    kernel.set_attribute(8, 3 * 64 * 64 * 4)
    return kernel


def build_operators(reflectors: torch.Tensor) -> torch.Tensor:
    batch = reflectors.shape[0]
    operators = torch.empty(
        (batch, 32, 32, 64, 64),
        device=reflectors.device,
        dtype=torch.float32,
    )
    BUILD_OPERATORS[(batch, ACTIVE_OPERATORS)](
        reflectors, operators, num_warps=2, num_stages=1
    )
    return operators


@torch.no_grad()
def candidate_stage(
    tridiagonal: torch.Tensor, reflectors: torch.Tensor
):
    batch = tridiagonal.shape[0]
    operators = build_operators(reflectors)
    vectors = torch.empty_like(tridiagonal)
    values = torch.empty((batch, 1024), device=tridiagonal.device)
    workspace = torch.empty_like(tridiagonal)
    fused_kernel().launch(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (tridiagonal, vectors, values, workspace, operators),
        shared_mem=3 * 64 * 64 * 4,
    )
    return vectors, values


@torch.no_grad()
def production_stage(
    tridiagonal: torch.Tensor, reflectors: torch.Tensor
):
    vectors, values = ORIGINAL_SOLVE(tridiagonal)
    vectors = ORIGINAL_REPLAY(vectors, reflectors)
    return vectors, values


def matrix(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED_SEED if rotation is None else _combine(DECLARED_SEED, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def capture_stage(data: torch.Tensor):
    captured = []

    def wrapper(band: torch.Tensor):
        tridiagonal, reflectors = ORIGINAL_REDUCE(band)
        captured.append(
            (tridiagonal.detach().clone(), reflectors.detach().clone())
        )
        return tridiagonal, reflectors

    original = sub._e549_band32_to_tridiagonal_n1024
    sub._e549_band32_to_tridiagonal_n1024 = wrapper
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = original
    if len(captured) != 1:
        raise RuntimeError(f"expected one E549 reduction, got {len(captured)}")
    return output, captured[0]


@contextmanager
def parent_candidate(enabled: bool):
    if not enabled:
        yield
        return
    state = {}

    def solve_proxy(tridiagonal: torch.Tensor):
        batch = tridiagonal.shape[0]
        state["tridiagonal"] = tridiagonal
        state["vectors"] = torch.empty_like(tridiagonal)
        state["values"] = torch.empty(
            (batch, 1024), device=tridiagonal.device
        )
        state["workspace"] = torch.empty_like(tridiagonal)
        return state["vectors"], state["values"]

    def replay_proxy(vectors: torch.Tensor, reflectors: torch.Tensor):
        if vectors is not state.get("vectors"):
            raise RuntimeError("unexpected E549 solve/replay ownership")
        operators = build_operators(reflectors)
        fused_kernel().launch(
            (vectors.shape[0] * 4, 1, 1),
            (256, 1, 1),
            (
                state["tridiagonal"],
                state["vectors"],
                state["values"],
                state["workspace"],
                operators,
            ),
            shared_mem=3 * 64 * 64 * 4,
        )
        return state["vectors"]

    old_solve = sub._e549_tridiag_solve1024
    old_replay = sub._e549_sparse_wy1024_replay
    sub._e549_tridiag_solve1024 = solve_proxy
    sub._e549_sparse_wy1024_replay = replay_proxy
    try:
        yield
    finally:
        sub._e549_tridiag_solve1024 = old_solve
        sub._e549_sparse_wy1024_replay = old_replay


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with parent_candidate(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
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


def paired(production, candidate, pairs: int) -> dict:
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        arms = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in arms:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


def checked(data: torch.Tensor, output) -> dict:
    result = check_implementation(data, output)
    return {
        "checker": [bool(result[0]), result[1]],
        "finite": bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        ),
    }


def comparison(production, candidate) -> dict:
    return {
        "vectors_bitwise": bool(torch.equal(production[0], candidate[0])),
        "values_bitwise": bool(torch.equal(production[1], candidate[1])),
        "vectors_max_abs": float(
            (production[0] - candidate[0]).abs().amax().item()
        ),
        "values_max_abs": float(
            (production[1] - candidate[1]).abs().amax().item()
        ),
    }


def markdown(result: dict) -> str:
    stage = result.get("stage_timing", {})
    parent_value = result.get("parent_timing", {})
    parent_ab = parent_value if isinstance(parent_value, dict) else {}
    rotation_value = result.get("rotation5907", {})
    rotation_row = rotation_value if isinstance(rotation_value, dict) else {}
    rotation_status = (
        str(rotation_value)
        if not isinstance(rotation_value, dict)
        else str(
            rotation_row.get("candidate", {})
            .get("checker", [False])[0]
        )
    )
    return f"""# E812 E549 fused tridiagonal solve + H64 replay

- Start SHA256: `{result['submission_sha256_start']}`
- Finish SHA256: `{result['submission_sha256_finish']}`
- Production was not edited; default CUDA stream on physical GPU1.

The CUDA candidate retains the production four-CTA tridiagonal solve
ownership.  Each CTA keeps its 256 eigenvector columns through sparse-WY
replay, loads each 64x64 operator once, and applies it to four column tiles.
This removes the intermediate 124 MiB clone and three of four repeated
operator reads.

| metric | result |
|---|---:|
| production solve+replay | {stage.get('production_median_ms', float('nan')):.4f} ms |
| fused solve+replay | {stage.get('candidate_median_ms', float('nan')):.4f} ms |
| stage paired saving | {stage.get('paired_saving_median_ms', float('nan')):.4f} ms |
| parent paired saving | {parent_ab.get('paired_saving_median_ms', float('nan')):.4f} ms |

Actual checker passed: {result.get('actual', {}).get('candidate', {}).get('checker', [False])[0]}.
Rotation5907 status: {rotation_status}.

Decision: **{result.get('decision', 'ABORT')}**.  Integration is recommended
only if the parent paired saving is at least 0.5 ms.
"""


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E812 E549 fused solve/replay CUDA ownership",
        "submission_sha256_start": START_HASH,
        "production_modified": False,
        "environment": environment(),
        "design": {
            "matrices": 31,
            "solve_ctas_per_matrix": 4,
            "eigen_columns_per_cta": 256,
            "replay_column_tiles_per_cta": 4,
            "operator_reuse": 4,
            "intermediate_clone_bytes": 31 * 1024 * 1024 * 4,
            "ordinary_gemm_replacement": False,
        },
    }
    error = None
    try:
        actual = matrix()
        production_parent, (tridiagonal, reflectors) = capture_stage(actual)
        production_micro = production_stage(tridiagonal, reflectors)
        candidate_micro = candidate_stage(tridiagonal, reflectors)
        torch.cuda.synchronize()
        result["micro_comparison"] = comparison(
            production_micro, candidate_micro
        )
        result["stage_timing"] = paired(
            lambda: production_stage(tridiagonal, reflectors),
            lambda: candidate_stage(tridiagonal, reflectors),
            STAGE_PAIRS,
        )
        candidate_parent = parent(actual, True)
        result["actual"] = {
            "production": checked(actual, production_parent),
            "candidate": checked(actual, candidate_parent),
            "comparison": comparison(production_parent, candidate_parent),
        }
        screen = {
            "values_bitwise": result["micro_comparison"]["values_bitwise"],
            "actual_strict": bool(
                result["actual"]["candidate"]["checker"][0]
                and result["actual"]["candidate"]["finite"]
            ),
            "stage_saving_at_least_0_5ms": (
                result["stage_timing"]["paired_saving_median_ms"] >= 0.5
            ),
        }
        result["screen_gate"] = screen
        if not all(screen.values()):
            result["rotation5907"] = (
                "not run: micro/actual screen did not clear the 0.5 ms gate"
            )
            result["parent_timing"] = (
                "not run: micro/actual screen did not clear the 0.5 ms gate"
            )
            result["gate"] = {
                "actual_and_rotation_strict": False,
                "parent_saving_at_least_0_5ms": False,
                "parent_wins_at_least_12_of_16": False,
            }
            result["decision"] = "NO_GO_SCREEN"
        else:
            rotation = matrix(ROTATION)
            production_rotation = parent(rotation, False)
            candidate_rotation = parent(rotation, True)
            result["rotation5907"] = {
                "production": checked(rotation, production_rotation),
                "candidate": checked(rotation, candidate_rotation),
                "comparison": comparison(
                    production_rotation, candidate_rotation
                ),
            }
            result["parent_timing"] = paired(
                lambda: parent(actual, False),
                lambda: parent(actual, True),
                PARENT_PAIRS,
            )
            gate = (
                result["parent_timing"]["paired_saving_median_ms"] >= 0.5
            )
            strict = bool(
                result["rotation5907"]["candidate"]["checker"][0]
                and result["rotation5907"]["candidate"]["finite"]
            )
            result["gate"] = {
                "actual_and_rotation_strict": strict,
                "parent_saving_at_least_0_5ms": gate,
                "parent_wins_at_least_12_of_16": (
                    result["parent_timing"]["candidate_wins"] >= 12
                ),
            }
            result["decision"] = (
                "RECOMMEND_INTEGRATION"
                if all(result["gate"].values())
                else "NO_GO_PARENT"
            )
    except Exception as exc:
        error = exc
        result["decision"] = "ABORT"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL_SOLVE
        sub._e549_sparse_wy1024_replay = ORIGINAL_REPLAY
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_REDUCE
        result["submission_sha256_finish"] = source_hash()
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        REPORT.write_text(markdown(result))
        print(json.dumps({
            "decision": result.get("decision"),
            "error": result.get("error"),
            "micro": result.get("micro_comparison"),
            "stage": result.get("stage_timing"),
            "actual": result.get("actual"),
            "rotation5907": result.get("rotation5907"),
            "parent": result.get("parent_timing"),
            "start_hash": START_HASH,
            "finish_hash": result["submission_sha256_finish"],
        }, indent=2), flush=True)
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
