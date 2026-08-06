"""E1009c LAPACK-even n128 blocked reducer sweep.

Sweeps Householder panel B=2/3/4 and 256/384/512 threads while retaining the
production tridiagonal solve, compact-WY replay, local RR repair, guards, and
fallbacks.  A full parent is entered only if the isolated reducer saves at
least 0.15 ms.  Research only; default CUDA queue; no Stream/Event APIs.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "c47c85b82e31ea63d444f06d70046504d70320dd0d09fa1137912f7f65f59706"
OUTPUT = ROOT / "results/e1009c_lapack_n128_reducer_sweep_c47c85b8.json"
DECLARED = 780001
ROTATIONS = (271828, 17, 5907, 99173, 20260703)
ORIGINAL_LEAF = sub._e196_lapack_n128_leaf_eigh
ORIGINAL_SAFE = sub._lapack_even_safe_solver
ORIGINAL_EIGH = torch.linalg.eigh
N = 128


def module_hash() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def workspace_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = DECLARED if rotation is None else _combine(DECLARED, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


def geometry(threads: int) -> tuple[int, int, int]:
    # Preserve the complete n128 matvec coverage.  G must be a power of two
    # because the template uses bit masking and subgroup shuffles.
    group = 1 if threads == 192 else (4 if threads == 512 else 2)
    pairs = threads // 32
    rows = 32
    return group, pairs, rows


@functools.cache
def reducer_kernel(panel: int, threads: int):
    group, pairs, rows = geometry(threads)
    warps = threads // 32
    name = f"e1009c_lapack_n128_reduce_b{panel}_t{threads}"
    source = sub._E185_N176_BLOCK4_REDUCE_SOURCE
    replacements = (
        (
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            f"constexpr int N=128,TRI=N*(N+1)/2,B={panel};",
        ),
        (sub._E185_N176_BLOCK4_REDUCE_NAME, name),
        ("__launch_bounds__(768,1)", f"__launch_bounds__({threads},1)"),
        ("total=tid<24?scratch[tid]:0.f", f"total=tid<{warps}?scratch[tid]:0.f"),
        ("constexpr int G=4;", f"constexpr int G={group};"),
        (
            "constexpr int PAIRS=16,ROWS=48;",
            f"constexpr int PAIRS={pairs},ROWS={rows};",
        ),
    )
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f"reducer template marker missing: {old}")
        source = source.replace(old, new)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def shared_bytes(panel: int) -> int:
    return (
        N * (N + 1) // 2 + 2 * panel * N + N + 32 + 2 * panel
    ) * 4


def allocate_reducer_outputs(data: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        "saved": torch.empty_like(data),
        "diagonal": torch.empty(data.shape[:-1], device=data.device),
        "off_diagonal": torch.empty(data.shape[:-1], device=data.device),
        "timers": torch.empty(
            (data.shape[0], 5), device=data.device, dtype=torch.int64
        ),
    }


def launch_reducer(
    data: torch.Tensor,
    outputs: dict[str, torch.Tensor],
    panel: int,
    threads: int,
) -> None:
    reducer_kernel(panel, threads).launch(
        (data.shape[0], 1, 1),
        (threads, 1, 1),
        (
            data,
            outputs["saved"],
            outputs["diagonal"],
            outputs["off_diagonal"],
            outputs["timers"],
        ),
        shared_mem=shared_bytes(panel),
    )


def launch_production_reducer(
    data: torch.Tensor, outputs: dict[str, torch.Tensor]
) -> None:
    sub._e196_lapack_n128_reduce_kernel().launch(
        (data.shape[0], 1, 1),
        (256, 1, 1),
        (
            data,
            outputs["saved"],
            outputs["diagonal"],
            outputs["off_diagonal"],
            outputs["timers"],
        ),
        shared_mem=sub._E196_N128_REDUCE_SHARED_BYTES,
    )


def elapsed(function) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    function()
    torch.cuda.synchronize()
    return (time.perf_counter_ns() - begin) / 1.0e6


def paired_stage(
    data: torch.Tensor,
    production_outputs: dict[str, torch.Tensor],
    candidate_outputs: dict[str, torch.Tensor],
    panel: int,
    threads: int,
    pairs: int = 12,
) -> dict:
    production = lambda: launch_production_reducer(data, production_outputs)
    candidate = lambda: launch_reducer(
        data, candidate_outputs, panel, threads
    )
    for function in (production, candidate, candidate, production):
        function()
    torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        rows.append(row)
    savings = [row["production"] - row["candidate"] for row in rows]
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(
            row["production"] for row in rows
        ),
        "candidate_median_ms": statistics.median(
            row["candidate"] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def reducer_quality(
    production: dict[str, torch.Tensor], candidate: dict[str, torch.Tensor]
) -> dict:
    row = torch.arange(N, device=production["saved"].device)[:, None]
    column = torch.arange(N, device=row.device)[None, :]
    # The reducer writes Householder rows 0..N-3 only.  The final two
    # tridiagonal columns have no reflector payload and remain uninitialized.
    reflector_mask = (column > row) & (row < N - 2)
    saved_error = (
        candidate["saved"][:, reflector_mask]
        - production["saved"][:, reflector_mask]
    )
    diagonal_error = candidate["diagonal"] - production["diagonal"]
    off_error = candidate["off_diagonal"] - production["off_diagonal"]
    return {
        "finite": bool(
            torch.isfinite(candidate["saved"][:, reflector_mask]).all().item()
            and torch.isfinite(candidate["diagonal"]).all().item()
            and torch.isfinite(candidate["off_diagonal"]).all().item()
        ),
        "saved_reflector_max_abs": float(saved_error.abs().max()),
        "saved_reflector_mean_abs": float(saved_error.abs().mean()),
        "diagonal_max_abs": float(diagonal_error.abs().max()),
        "off_diagonal_max_abs": float(off_error.abs().max()),
    }


@torch.no_grad()
def candidate_leaf(data: torch.Tensor, panel: int, threads: int):
    outputs = allocate_reducer_outputs(data)
    launch_reducer(data, outputs, panel, threads)
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    sub._e196_lapack_n128_solve_kernel().launch(
        (data.shape[0], 1, 1),
        (256, 1, 1),
        (
            outputs["diagonal"],
            outputs["off_diagonal"],
            vectors,
            values,
            outputs["timers"],
        ),
        shared_mem=sub._N128_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(
        vectors,
        outputs["saved"],
        factor_warps=2,
        block_cols=128,
    ), values


@contextlib.contextmanager
def patched_leaf(panel: int | None, threads: int | None, audit: dict | None):
    def wrapped(data: torch.Tensor):
        if audit is not None:
            audit["leaf_batches"].append(int(data.shape[0]))
        if panel is None:
            return ORIGINAL_LEAF(data)
        return candidate_leaf(data, panel, threads)

    sub._e196_lapack_n128_leaf_eigh = wrapped
    try:
        yield
    finally:
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL_LEAF


@torch.no_grad()
def parent(
    matrix: torch.Tensor,
    panel: int | None,
    threads: int | None,
    *,
    audit_enabled: bool = False,
):
    audit = {
        "leaf_batches": [],
        "safe_solver_batches": [],
        "full_exact_calls": 0,
        "full_exact_rows": 0,
    }

    def safe(data: torch.Tensor):
        audit["safe_solver_batches"].append(int(data.shape[0]))
        return ORIGINAL_SAFE(data)

    def eigh(data: torch.Tensor, *args, **kwargs):
        if data.ndim == 3 and data.shape[-2:] == (512, 512):
            audit["full_exact_calls"] += 1
            audit["full_exact_rows"] += int(data.shape[0])
        return ORIGINAL_EIGH(data, *args, **kwargs)

    if audit_enabled:
        sub._lapack_even_safe_solver = safe
        torch.linalg.eigh = eigh
    try:
        with patched_leaf(panel, threads, audit if audit_enabled else None):
            output = sub.custom_kernel(matrix)
    finally:
        sub._lapack_even_safe_solver = ORIGINAL_SAFE
        torch.linalg.eigh = ORIGINAL_EIGH
    return output, audit


def paired_parent(
    matrix: torch.Tensor, panel: int, threads: int, pairs: int = 20
) -> dict:
    production = lambda: parent(matrix, None, None)[0]
    candidate = lambda: parent(matrix, panel, threads)[0]
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        row = {}
        for label, function in order:
            row[label] = elapsed(function)
        rows.append(row)
    savings = [row["production"] - row["candidate"] for row in rows]
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(
            row["production"] for row in rows
        ),
        "candidate_median_ms": statistics.median(
            row["candidate"] for row in rows
        ),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "rows": rows,
    }


@torch.no_grad()
def capture_leaf_phases(matrix: torch.Tensor):
    captured = []
    calls = []

    def wrapped(data: torch.Tensor):
        index = len(calls)
        phase = (
            "main_fast_leaves"
            if index == 0
            else "guarded_top16_rr"
            if index == 1
            else "safe_fallback_leaf"
        )
        calls.append(
            {"index": index, "phase": phase, "shape": list(data.shape)}
        )
        if not captured or data.shape[0] > captured[0].shape[0]:
            captured[:] = [data.detach().clone()]
        return ORIGINAL_LEAF(data)

    sub._e196_lapack_n128_leaf_eigh = wrapped
    try:
        output = sub.custom_kernel(matrix)
    finally:
        sub._e196_lapack_n128_leaf_eigh = ORIGINAL_LEAF
    if not captured:
        raise RuntimeError("no LAPACK n128 leaves captured")
    return output, calls, captured[0]


@torch.no_grad()
def main() -> None:
    if module_hash() != EXPECTED:
        raise RuntimeError(f"frozen source drift: {module_hash()}")
    workspace_history = [{"phase": "start", "sha256": workspace_hash()}]
    matrix = matrix_for()
    baseline_output, calls, leaves = capture_leaf_phases(matrix)
    baseline_checker = list(check_implementation(matrix, baseline_output))
    del baseline_output
    production_outputs = allocate_reducer_outputs(leaves)
    launch_production_reducer(leaves, production_outputs)
    torch.cuda.synchronize()

    sweep = []
    configurations = ((2, 192), (2, 256), (3, 256), (4, 256))
    for panel, threads in configurations:
            candidate_outputs = allocate_reducer_outputs(leaves)
            launch_reducer(leaves, candidate_outputs, panel, threads)
            torch.cuda.synchronize()
            row = {
                "panel": panel,
                "threads": threads,
                "geometry": {
                    "matvec_group": geometry(threads)[0],
                    "trailing_pairs": geometry(threads)[1],
                    "trailing_rows": geometry(threads)[2],
                    "shared_bytes": shared_bytes(panel),
                },
                "quality": reducer_quality(
                    production_outputs, candidate_outputs
                ),
                "timing": paired_stage(
                    leaves,
                    production_outputs,
                    candidate_outputs,
                    panel,
                    threads,
                ),
            }
            sweep.append(row)
            print(json.dumps(row), flush=True)
            del candidate_outputs
    workspace_history.append(
        {"phase": "after_stage", "sha256": workspace_hash()}
    )
    safe = [row for row in sweep if row["quality"]["finite"]]
    selected = max(
        safe,
        key=lambda row: row["timing"]["paired_saving_median_ms"],
        default=None,
    )
    parent_timing = None
    actual = None
    rotations = []
    decision = "NO_GO_STAGE"
    if (
        selected is not None
        and selected["timing"]["paired_saving_median_ms"] >= 0.15
    ):
        panel = selected["panel"]
        threads = selected["threads"]
        production, production_audit = parent(
            matrix, None, None, audit_enabled=True
        )
        candidate, candidate_audit = parent(
            matrix, panel, threads, audit_enabled=True
        )
        actual = {
            "production_checker": list(
                check_implementation(matrix, production)
            ),
            "candidate_checker": list(check_implementation(matrix, candidate)),
            "production_repair": production_audit,
            "candidate_repair": candidate_audit,
            "repair_parity": production_audit == candidate_audit,
        }
        del production, candidate
        if actual["candidate_checker"][0] and actual["repair_parity"]:
            parent_timing = paired_parent(matrix, panel, threads)
            if parent_timing["paired_saving_median_ms"] >= 0.25:
                decision = "ROTATION_GATE"
                for rotation in ROTATIONS:
                    local = matrix_for(rotation)
                    base, base_audit = parent(
                        local, None, None, audit_enabled=True
                    )
                    output, output_audit = parent(
                        local, panel, threads, audit_enabled=True
                    )
                    row = {
                        "rotation": rotation,
                        "production_checker": list(
                            check_implementation(local, base)
                        ),
                        "candidate_checker": list(
                            check_implementation(local, output)
                        ),
                        "production_repair": base_audit,
                        "candidate_repair": output_audit,
                        "repair_parity": base_audit == output_audit,
                    }
                    rotations.append(row)
                    del local, base, output
                    if not row["candidate_checker"][0] or not row["repair_parity"]:
                        decision = "NO_GO_ROTATION"
                        break
                else:
                    decision = "PROMOTE_RESEARCH"
            else:
                decision = "NO_GO_PARENT"
        else:
            decision = "NO_GO_ACTUAL"
    workspace_history.append(
        {"phase": "finish", "sha256": workspace_hash()}
    )
    result = {
        "experiment": "E1009c LAPACK n128 reducer B/thread sweep",
        "frozen_source_sha256": EXPECTED,
        "module_source": str(Path(sub.__file__)),
        "default_queue_only": True,
        "baseline_checker": baseline_checker,
        "leaf_calls_actual": calls,
        "largest_leaf_shape": list(leaves.shape),
        "sweep": sweep,
        "selected": selected,
        "stage_gate_ms": 0.15,
        "parent_gate_ms": 0.25,
        "actual": actual,
        "parent": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "workspace_submission_history": workspace_history,
        "frozen_source_sha256_at_finish": module_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
