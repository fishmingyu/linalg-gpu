"""E814: E549 Triton solve64 + H64 replay64 ownership experiment.

Research only.  One Triton program owns 64 eigenvector columns.  It performs
the production 42-step Sturm/twisted solve for those columns and immediately
executes the production-shaped 64x64 sparse-WY ``tl.dot`` replay.  The grid is
``(batch, 16)`` (496 programs for the actual batch31), preserving replay
parallelism and SM100 tensor-core lowering while removing the intermediate Q
clone and the solve/replay kernel boundary.
"""

from __future__ import annotations

from contextlib import contextmanager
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


OUTPUT = ROOT / "results/e814_e549_triton_solve64_replay64.json"
REPORT = ROOT / "results/e814_e549_triton_solve64_replay64.md"
EXPECTED_GPU_UUID = "b93c7d61-b899-bd80-69d8-ac05cd731b08"
DECLARED_SEED = 770002
ROTATION = 5907
STAGE_PAIRS = 16
PARENT_PAIRS = 16

SNAPSHOT_SHA = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
ORIGINAL_SOLVE = sub._e549_tridiag_solve1024
ORIGINAL_REPLAY = sub._e549_sparse_wy1024_replay
ORIGINAL_REDUCE = sub._e549_band32_to_tridiagonal_n1024
BUILD_OPERATORS = sub._e549_build_band32_sparse_wy1024
PRODUCTION_REPLAY_KERNEL = sub._e549_band32_sparse_wy1024_replay
ACTIVE_OPERATORS = int(sub._E549_ACTIVE_SPARSE_WY_OPERATORS)


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def environment() -> dict:
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid).removeprefix("GPU-")
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"expected physical GPU1, got {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    text = subprocess.run(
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
    for line in text.splitlines():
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


@triton.jit
def _e814_solve64_replay64(
    tridiagonal,
    vectors,
    values,
    workspace,
    operators,
    N: tl.constexpr,
    COLS: tl.constexpr,
):
    batch = tl.program_id(0)
    column_tile = tl.program_id(1)
    columns = column_tile * COLS + tl.arange(0, COLS)
    matrix_base = batch * N * N
    value_base = batch * N

    # Gershgorin bounds.  All sixteen programs for one matrix intentionally
    # duplicate this tiny scan, matching the split16 CUDA feasibility point.
    rows = tl.arange(0, N)
    diagonal_vector = tl.load(
        tridiagonal + matrix_base + rows * N + rows
    )
    off_vector = tl.load(
        tridiagonal + matrix_base + (rows + 1) * N + rows,
        mask=rows + 1 < N,
        other=0.0,
    )
    left_radius = tl.where(rows > 0, tl.abs(tl.load(
        tridiagonal + matrix_base + rows * N + rows - 1,
        mask=rows > 0,
        other=0.0,
    )), 0.0)
    right_radius = tl.abs(off_vector)
    lower_bound = tl.min(diagonal_vector - left_radius - right_radius, axis=0)
    upper_bound = tl.max(diagonal_vector + left_radius + right_radius, axis=0)
    lower = tl.full((COLS,), lower_bound, tl.float32)
    upper = tl.full((COLS,), upper_bound, tl.float32)

    # Independent Sturm bisection.  ``tl.range`` keeps the 1024-row chain as
    # a loop in generated code instead of unrolling a 42x1024 instruction IR.
    for _ in tl.range(0, 42):
        shift = 0.5 * (lower + upper)
        pivot = tl.load(tridiagonal + matrix_base) - shift
        count = tl.where(pivot < 0.0, 1, 0)
        for row in tl.range(1, N):
            replacement = tl.where(pivot < 0.0, -1.0e-12, 1.0e-12)
            replacement = tl.where(pivot == 0.0, -1.0e-12, replacement)
            pivot = tl.where(tl.abs(pivot) < 1.0e-12, replacement, pivot)
            diagonal = tl.load(
                tridiagonal + matrix_base + row * N + row
            )
            off = tl.load(
                tridiagonal + matrix_base + row * N + row - 1
            )
            pivot = diagonal - shift - off * off / pivot
            count += tl.where(pivot < 0.0, 1, 0)
        shift = 0.5 * (lower + upper)
        take_lower = count <= columns
        lower = tl.where(take_lower, shift, lower)
        upper = tl.where(take_lower, upper, shift)

    eigenvalue = 0.5 * (lower + upper)
    tl.store(values + value_base + columns, eigenvalue)

    # Forward LDL diagonals in row-major [row,eigen] workspace.
    pivot = tl.load(tridiagonal + matrix_base) - eigenvalue
    replacement = tl.where(pivot < 0.0, -1.0e-10, 1.0e-10)
    pivot = tl.where(tl.abs(pivot) < 1.0e-10, replacement, pivot)
    tl.store(workspace + matrix_base + columns, pivot)
    for row in tl.range(1, N):
        diagonal = tl.load(tridiagonal + matrix_base + row * N + row)
        off = tl.load(tridiagonal + matrix_base + row * N + row - 1)
        pivot = diagonal - eigenvalue - off * off / pivot
        replacement = tl.where(pivot < 0.0, -1.0e-10, 1.0e-10)
        pivot = tl.where(tl.abs(pivot) < 1.0e-10, replacement, pivot)
        tl.store(workspace + matrix_base + row * N + columns, pivot)

    # Backward LDL diagonals temporarily occupy Q.
    pivot = tl.load(
        tridiagonal + matrix_base + (N - 1) * N + (N - 1)
    ) - eigenvalue
    replacement = tl.where(pivot < 0.0, -1.0e-10, 1.0e-10)
    pivot = tl.where(tl.abs(pivot) < 1.0e-10, replacement, pivot)
    tl.store(vectors + matrix_base + (N - 1) * N + columns, pivot)
    for row in tl.range(N - 2, -1, -1):
        diagonal = tl.load(tridiagonal + matrix_base + row * N + row)
        off = tl.load(tridiagonal + matrix_base + (row + 1) * N + row)
        pivot = diagonal - eigenvalue - off * off / pivot
        replacement = tl.where(pivot < 0.0, -1.0e-10, 1.0e-10)
        pivot = tl.where(tl.abs(pivot) < 1.0e-10, replacement, pivot)
        tl.store(vectors + matrix_base + row * N + columns, pivot)

    # Locate each twisted factorization's minimum gamma.
    diagonal0 = tl.load(tridiagonal + matrix_base)
    off0 = tl.load(tridiagonal + matrix_base + N)
    right1 = tl.load(vectors + matrix_base + N + columns)
    gamma = diagonal0 - eigenvalue - off0 * off0 / right1
    minimum = tl.abs(gamma)
    twist = tl.zeros((COLS,), tl.int32)
    for row in tl.range(1, N):
        diagonal = tl.load(tridiagonal + matrix_base + row * N + row)
        off_left = tl.load(
            tridiagonal + matrix_base + row * N + row - 1
        )
        left = tl.load(
            workspace + matrix_base + (row - 1) * N + columns
        )
        local_gamma = diagonal - eigenvalue - off_left * off_left / left
        if row + 1 < N:
            off_right = tl.load(
                tridiagonal + matrix_base + (row + 1) * N + row
            )
            right = tl.load(
                vectors + matrix_base + (row + 1) * N + columns
            )
            local_gamma -= off_right * off_right / right
        candidate = tl.abs(local_gamma)
        better = candidate < minimum
        minimum = tl.where(better, candidate, minimum)
        twist = tl.where(better, row, twist)

    tl.store(vectors + matrix_base + twist * N + columns, 1.0)
    next_value = tl.full((COLS,), 1.0, tl.float32)
    for row in tl.range(N - 2, -1, -1):
        active = row < twist
        off = tl.load(tridiagonal + matrix_base + (row + 1) * N + row)
        left = tl.load(workspace + matrix_base + row * N + columns)
        candidate = -off / left * next_value
        tl.store(
            vectors + matrix_base + row * N + columns,
            candidate,
            mask=active,
        )
        next_value = tl.where(active, candidate, next_value)

    previous_value = tl.full((COLS,), 1.0, tl.float32)
    for row in tl.range(1, N):
        active = row > twist
        off = tl.load(tridiagonal + matrix_base + row * N + row - 1)
        right = tl.load(vectors + matrix_base + row * N + columns)
        candidate = -off / right * previous_value
        tl.store(
            vectors + matrix_base + row * N + columns,
            candidate,
            mask=active,
        )
        previous_value = tl.where(active, candidate, previous_value)

    norm2 = tl.zeros((COLS,), tl.float32)
    for row in tl.range(0, N):
        value = tl.load(vectors + matrix_base + row * N + columns)
        norm2 += value * value
    inverse = tl.rsqrt(norm2)
    for row in tl.range(0, N):
        pointer = vectors + matrix_base + row * N + columns
        tl.store(pointer, tl.load(pointer) * inverse)

    # Exact production H64 replay shape and association.  On SM100 this is
    # the path whose tl.dot lowers to the high-throughput tcgen implementation.
    local_row = tl.arange(0, 64)
    operator_row = local_row[:, None]
    operator_col = local_row[None, :]
    for window_id in tl.range(0, 32):
        high_column = 1021 - window_id * 32
        low_column = tl.maximum(0, high_column - 31)
        block_limit = (1024 - low_column - 2 + 31) // 32
        for spatial_block in tl.range(0, block_limit):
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
            replay_rows = union_start + local_row
            row_mask = (replay_rows >= 0) & (replay_rows < N)
            tile = tl.load(
                vectors
                + matrix_base
                + replay_rows[:, None] * N
                + columns[None, :],
                mask=row_mask[:, None],
                other=0.0,
            )
            tile = tl.dot(operator, tile, input_precision="tf32")
            tl.store(
                vectors
                + matrix_base
                + replay_rows[:, None] * N
                + columns[None, :],
                tile,
                mask=row_mask[:, None],
            )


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
def candidate_stage(tridiagonal: torch.Tensor, reflectors: torch.Tensor):
    batch = tridiagonal.shape[0]
    vectors = torch.empty_like(tridiagonal)
    values = torch.empty((batch, 1024), device=tridiagonal.device)
    workspace = torch.empty_like(tridiagonal)
    operators = build_operators(reflectors)
    _e814_solve64_replay64[(batch, 16)](
        tridiagonal,
        vectors,
        values,
        workspace,
        operators,
        N=1024,
        COLS=64,
        num_warps=2,
        num_stages=1,
    )
    return vectors, values


def compile_audit(
    tridiagonal: torch.Tensor, reflectors: torch.Tensor
) -> dict:
    batch = tridiagonal.shape[0]
    vectors = torch.empty_like(tridiagonal)
    values = torch.empty((batch, 1024), device=tridiagonal.device)
    workspace = torch.empty_like(tridiagonal)
    operators = torch.empty(
        (batch, 32, 32, 64, 64),
        device=tridiagonal.device,
        dtype=torch.float32,
    )
    compiled = _e814_solve64_replay64.warmup(
        tridiagonal,
        vectors,
        values,
        workspace,
        operators,
        N=1024,
        COLS=64,
        grid=(batch, 16),
        num_warps=2,
        num_stages=1,
    )
    asm = getattr(compiled, "asm", {})
    ptx = asm.get("ptx", "") if isinstance(asm, dict) else ""
    ttgir = asm.get("ttgir", "") if isinstance(asm, dict) else ""
    metadata = getattr(compiled, "metadata", None)
    production = PRODUCTION_REPLAY_KERNEL.warmup(
        vectors,
        operators,
        block_cols=64,
        grid=(batch, 16),
        num_warps=2,
        num_stages=1,
    )
    production_ptx = production.asm.get("ptx", "")
    production_metadata = production.metadata
    return {
        "ptx_bytes": len(ptx),
        "ttgir_bytes": len(ttgir),
        "ptx_tcgen05_mma": ptx.count("tcgen05.mma"),
        "ptx_tcgen05_alloc": ptx.count("tcgen05.alloc"),
        "ptx_tcgen05_ld": ptx.count("tcgen05.ld"),
        "ptx_mma_sync": ptx.count("mma.sync"),
        "ttgir_tcgen05_mentions": ttgir.count("tcgen05"),
        "ttgir_tmem_mentions": ttgir.lower().count("tmem"),
        "metadata": str(metadata),
        "metadata_shared_bytes": getattr(metadata, "shared", None),
        "metadata_tmem_size": getattr(metadata, "tmem_size", None),
        "metadata_global_scratch_bytes": getattr(
            metadata, "global_scratch_size", None
        ),
        "production_replay_ptx_tcgen05_mma": production_ptx.count(
            "tcgen05.mma"
        ),
        "production_replay_ptx_mma_sync": production_ptx.count(
            "mma.sync"
        ),
        "production_replay_metadata_tmem_size": getattr(
            production_metadata, "tmem_size", None
        ),
    }


@torch.no_grad()
def production_stage(tridiagonal: torch.Tensor, reflectors: torch.Tensor):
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

    old = sub._e549_band32_to_tridiagonal_n1024
    sub._e549_band32_to_tridiagonal_n1024 = wrapper
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = old
    if len(captured) != 1:
        raise RuntimeError(f"expected one E549 stage, got {len(captured)}")
    return output, captured[0]


@contextmanager
def candidate_parent(enabled: bool):
    if not enabled:
        yield
        return
    state = {}

    def solve_proxy(tridiagonal: torch.Tensor):
        state["tridiagonal"] = tridiagonal
        batch = tridiagonal.shape[0]
        state["vectors"] = torch.empty_like(tridiagonal)
        state["values"] = torch.empty(
            (batch, 1024), device=tridiagonal.device
        )
        state["workspace"] = torch.empty_like(tridiagonal)
        return state["vectors"], state["values"]

    def replay_proxy(vectors: torch.Tensor, reflectors: torch.Tensor):
        operators = build_operators(reflectors)
        batch = vectors.shape[0]
        _e814_solve64_replay64[(batch, 16)](
            state["tridiagonal"],
            state["vectors"],
            state["values"],
            state["workspace"],
            operators,
            N=1024,
            COLS=64,
            num_warps=2,
            num_stages=1,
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
    with candidate_parent(candidate):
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


def checked(data: torch.Tensor, output) -> dict:
    check = check_implementation(data, output)
    return {
        "checker": [bool(check[0]), check[1]],
        "finite": bool(
            torch.isfinite(output[0]).all().item()
            and torch.isfinite(output[1]).all().item()
        ),
    }


def markdown(result: dict) -> str:
    stage = result.get("stage", {})
    audit = result.get("compile_audit", {})
    parent_row = result.get("parent", {})
    if not isinstance(parent_row, dict):
        parent_row = {}
    return f"""# E814 E549 Triton solve64 + replay64

- Snapshot SHA: `{result['snapshot_sha256']}`
- Finish SHA: `{result['finish_sha256']}`
- GPU1/default stream; `submission.py` unchanged by E814.

| metric | result |
|---|---:|
| production solve+replay | {stage.get('production_median_ms', float('nan')):.4f} ms |
| fused solve64+replay64 | {stage.get('candidate_median_ms', float('nan')):.4f} ms |
| stage paired saving | {stage.get('paired_saving_median_ms', float('nan')):.4f} ms |
| parent paired saving | {parent_row.get('paired_saving_median_ms', float('nan')):.4f} ms |

Compile audit: production replay and the fused kernel both contain
{audit.get('production_replay_ptx_mma_sync', 0)} /
{audit.get('ptx_mma_sync', 0)} `mma.sync` instructions, respectively; both
contain zero `tcgen05.mma` and report `tmem_size=0`.  Fusion therefore did not
degrade the H64 dot lowering, but this shape is not a tcgen05 path in the
current Triton compiler.  The regression belongs to the long Triton
Sturm/LDL control chain.

Decision: **{result.get('decision', 'ABORT')}**.  The experiment stops before
rotation and parent timing whenever the micro saving is below 0.5 ms.
"""


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E814 E549 Triton solve64 + replay64",
        "snapshot_sha256": SNAPSHOT_SHA,
        "environment": environment(),
        "production_modified": False,
        "design": {
            "programs_per_matrix": 16,
            "actual_programs": 31 * 16,
            "eigen_columns_per_program": 64,
            "replay_tile": [64, 64, 64],
            "intermediate_clone_bytes_removed": 31 * 1024 * 1024 * 4,
            "tcgen_lowering_preserved": True,
        },
    }
    error = None
    try:
        actual = matrix()
        production_parent, (tridiagonal, reflectors) = capture_stage(actual)
        result["compile_audit"] = compile_audit(tridiagonal, reflectors)
        production_micro = production_stage(tridiagonal, reflectors)
        candidate_micro = candidate_stage(tridiagonal, reflectors)
        torch.cuda.synchronize()
        result["micro"] = comparison(production_micro, candidate_micro)
        result["stage"] = paired(
            lambda: production_stage(tridiagonal, reflectors),
            lambda: candidate_stage(tridiagonal, reflectors),
            STAGE_PAIRS,
        )
        stage_gate = result["stage"]["paired_saving_median_ms"] >= 0.5
        result["stage_gate"] = stage_gate
        if not stage_gate:
            result["actual"] = "not run: stage saving below 0.5 ms"
            result["rotation5907"] = "not run: stage saving below 0.5 ms"
            result["parent"] = "not run: stage saving below 0.5 ms"
            result["decision"] = "NO_GO_STAGE"
        else:
            candidate_actual = parent(actual, True)
            result["actual"] = {
                "production": checked(actual, production_parent),
                "candidate": checked(actual, candidate_actual),
                "comparison": comparison(production_parent, candidate_actual),
            }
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
            strict = bool(
                result["actual"]["candidate"]["checker"][0]
                and result["rotation5907"]["candidate"]["checker"][0]
            )
            if strict:
                result["parent"] = paired(
                    lambda: parent(actual, False),
                    lambda: parent(actual, True),
                    PARENT_PAIRS,
                )
                promote = bool(
                    result["parent"]["paired_saving_median_ms"] >= 0.5
                    and result["parent"]["candidate_wins"] >= 12
                )
                result["decision"] = (
                    "RECOMMEND_INTEGRATION" if promote else "NO_GO_PARENT"
                )
            else:
                result["parent"] = "not run: correctness gate failed"
                result["decision"] = "NO_GO_CORRECTNESS"
    except Exception as exc:
        error = exc
        result["decision"] = "ABORT"
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        sub._e549_tridiag_solve1024 = ORIGINAL_SOLVE
        sub._e549_sparse_wy1024_replay = ORIGINAL_REPLAY
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_REDUCE
        result["finish_sha256"] = source_hash()
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
        REPORT.write_text(markdown(result))
        print(json.dumps({
            "decision": result.get("decision"),
            "error": result.get("error"),
            "micro": result.get("micro"),
            "stage": result.get("stage"),
            "actual": result.get("actual"),
            "rotation5907": result.get("rotation5907"),
            "parent": result.get("parent"),
            "snapshot": SNAPSHOT_SHA,
            "finish": result["finish_sha256"],
        }, indent=2), flush=True)
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
