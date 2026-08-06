"""Bounded feasibility gate for replacing E549's B32 chase/solve/replay.

The measured prototype treats a half-bandwidth-32 matrix as a 32-by-32 block
tridiagonal matrix and performs a batched block-Thomas shift-invert solve.  It
is deliberately optimistic: shifts are supplied, so block-Sturm eigenvalue
localization is excluded.  If this vector-formation core alone misses 20 ms,
the direct-band route is closed without implementing the still more expensive
eigenvalue search.

On that NO-GO branch the harness also measures the actual 31-panel dense-to-
band reduction and a same-stream dependent-launch floor for 31 panel launches
and its six-launch-per-panel graph.  ``submission.py`` is never patched.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "3104f2f4fb026a5e649568bf6e438c8b573ad50008c0a87d37e970666f6a6c54"
EXPECTED_VISIBLE_GPU = "2"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e665_b32_direct_block_feasibility.json"
DECLARED_SEED = 770002
BLOCK = 32
N = 1024
FULL_SHIFTS = 1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(result: dict, stage: str) -> None:
    observed = source_hash()
    result.setdefault("hash_watchdog", []).append(
        {"stage": stage, "sha256": observed, "matches": observed == EXPECTED_HASH}
    )
    print(f"hash stage={stage} sha={observed} match={observed == EXPECTED_HASH}", flush=True)
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {observed}")


def environment_audit() -> dict:
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible != EXPECTED_VISIBLE_GPU:
        raise RuntimeError(f"expected visible GPU2, got {visible!r}")
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    uuid = str(props.uuid)
    if uuid != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong GPU UUID {uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError(f"non-default stream {current} != {default}")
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
        if len(fields) < 3:
            continue
        if fields[1].removeprefix("GPU-") == uuid and int(fields[0]) != os.getpid():
            foreign.append({"pid": int(fields[0]), "memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign GPU2 processes: {foreign}")
    return {
        "cuda_visible_devices": visible,
        "logical_device": device,
        "name": props.name,
        "uuid": uuid,
        "default_stream_verified": True,
        "foreign_compute_processes": foreign,
    }


def exact_mask(data: torch.Tensor) -> torch.Tensor:
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def actual_inputs():
    effective_seed = benchmark_input_seed(DECLARED_SEED)
    data = generate_input(60, N, 2, effective_seed, "mixed")
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    native_input = exact[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=False,
        symmetric_update=True,
    )
    band = torch.cat((reduced, native_input), dim=0)
    return data, exact, dense, band, {
        "declared_seed": DECLARED_SEED,
        "effective_seed": effective_seed,
        "exact": int(exact.shape[0]),
        "dense_reduced": int(dense.shape[0]),
        "native_band": int(native_input.shape[0]),
    }


@torch.no_grad()
def block_tridiagonal_parts(matrix: torch.Tensor, block: int = BLOCK):
    batch, n, _ = matrix.shape
    if n % block:
        raise ValueError("matrix order must be divisible by block size")
    count = n // block
    diagonal = torch.stack(
        [matrix[:, i * block : (i + 1) * block, i * block : (i + 1) * block]
         for i in range(count)],
        dim=1,
    ).contiguous()
    lower = torch.stack(
        [matrix[:, (i + 1) * block : (i + 2) * block, i * block : (i + 1) * block]
         for i in range(count - 1)],
        dim=1,
    ).contiguous()
    return diagonal, lower


@torch.no_grad()
def block_thomas_shift_solve(
    diagonal: torch.Tensor,
    lower: torch.Tensor,
    shifts: torch.Tensor,
    rhs: torch.Tensor,
) -> torch.Tensor:
    """Solve one RHS for every supplied shift using 32x32 block Thomas.

    Shapes are diagonal=(B,NB,32,32), lower=(B,NB-1,32,32),
    shifts=(B,S), rhs=(B,S,NB,32,1).  The return is (B,N,S).
    """
    batch, blocks, block, _ = diagonal.shape
    shift_count = shifts.shape[1]
    transfers = []
    solved_rhs = []
    adjusted_rhs = rhs[:, :, 0]
    identity_shift = shifts[:, :, None]

    for index in range(blocks):
        schur = diagonal[:, None, index].expand(
            batch, shift_count, block, block
        ).clone()
        schur.diagonal(dim1=-2, dim2=-1).sub_(identity_shift)
        if index:
            schur.sub_(
                lower[:, None, index - 1]
                @ transfers[index - 1]
            )
        lu, pivots, _ = torch.linalg.lu_factor_ex(schur, check_errors=False)
        if index + 1 < blocks:
            upper = lower[:, None, index].mT.expand(
                batch, shift_count, block, block
            )
            combined = torch.cat((upper, adjusted_rhs), dim=-1)
            solved = torch.linalg.lu_solve(lu, pivots, combined)
            transfer = solved[..., :block]
            y = solved[..., block:]
            transfers.append(transfer)
            solved_rhs.append(y)
            adjusted_rhs = rhs[:, :, index + 1] - lower[:, None, index] @ y
        else:
            y = torch.linalg.lu_solve(lu, pivots, adjusted_rhs)
            solved_rhs.append(y)

    solution = solved_rhs[-1]
    reversed_blocks = [solution]
    for index in range(blocks - 2, -1, -1):
        solution = solved_rhs[index] - transfers[index] @ solution
        reversed_blocks.append(solution)
    ordered = torch.stack(tuple(reversed(reversed_blocks)), dim=2)
    # (B,S,NB,b,1) -> (B,N,S)
    return (
        ordered.squeeze(-1)
        .reshape(batch, shift_count, blocks * block)
        .transpose(1, 2)
        .contiguous()
    )


def rhs_for(batch: int, shifts: int, blocks: int, block: int, device):
    rows = torch.arange(blocks * block, device=device, dtype=torch.float32)
    columns = torch.arange(shifts, device=device, dtype=torch.float32)
    values = torch.sin(
        rows[None, None, :] * 0.0137
        + columns[None, :, None] * 0.0173
        + torch.arange(batch, device=device, dtype=torch.float32)[:, None, None] * 0.0191
    )
    return values.reshape(batch, shifts, blocks, block, 1).contiguous()


@torch.no_grad()
def representative_shifts(matrix: torch.Tensor, count: int):
    diagonal = matrix.diagonal(dim1=-2, dim2=-1)
    radius = matrix.abs().sum(dim=-1) - diagonal.abs()
    low = (diagonal - radius).amin(dim=-1)
    high = (diagonal + radius).amax(dim=-1)
    fraction = (torch.arange(count, device=matrix.device, dtype=torch.float32) + 0.5) / count
    return low[:, None] + (high - low)[:, None] * fraction[None, :]


@torch.no_grad()
def time_block_solve(diagonal, lower, matrix, shift_count: int) -> dict:
    shifts = representative_shifts(matrix, shift_count)
    rhs = rhs_for(matrix.shape[0], shift_count, diagonal.shape[1], BLOCK, matrix.device)
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = block_thomas_shift_solve(diagonal, lower, shifts, rhs)
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    finite = bool(torch.isfinite(output).all().item())
    del output, shifts, rhs
    return {
        "shift_count": shift_count,
        "elapsed_ms": elapsed,
        "ms_per_shift": elapsed / shift_count,
        "linear_full1024_ms": elapsed * FULL_SHIFTS / shift_count,
        "output_finite": finite,
    }


def residual_metrics(matrix, vectors, values) -> dict:
    n = matrix.shape[-1]
    epsn = torch.finfo(torch.float32).eps * n
    av = matrix @ vectors
    residual = av - vectors * values[:, None, :]
    scale = matrix.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    eigen_scaled = residual.abs().sum(dim=1).amax(dim=1) / (epsn * scale)
    identity = torch.eye(vectors.shape[-1], device=matrix.device).expand(
        matrix.shape[0], -1, -1
    )
    orth_scaled = (
        (vectors.mT @ vectors - identity).abs().sum(dim=1).amax(dim=1) / epsn
    )
    return {
        "max_eigen_scaled": float(eigen_scaled.amax().item()),
        "max_orth_scaled": float(orth_scaled.amax().item()),
        "all_finite": bool(
            torch.isfinite(vectors).all().item()
            and torch.isfinite(values).all().item()
        ),
    }


@torch.no_grad()
def small_numerical_prototype(band: torch.Tensor) -> dict:
    n = 128
    k = 24
    first = band[:1, :n, :n]
    first = (0.5 * (first + first.mT)).contiguous()
    exact_values, _ = torch.linalg.eigh(first)
    start = (n - k) // 2
    target = exact_values[:, start : start + k]
    left_gap = target - exact_values[:, start - 1 : start + k - 1]
    right_gap = exact_values[:, start + 1 : start + k + 1] - target
    local_gap = torch.minimum(left_gap, right_gap).clamp_min(1.0e-7)
    shifts = target + 0.05 * local_gap
    diagonal, lower = block_tridiagonal_parts(first)
    rhs = rhs_for(1, k, n // BLOCK, BLOCK, first.device)
    first_vectors = block_thomas_shift_solve(diagonal, lower, shifts, rhs)
    first_vectors = torch.nn.functional.normalize(first_vectors, dim=1)
    second_rhs = first_vectors.transpose(1, 2).reshape(
        1, k, n // BLOCK, BLOCK, 1
    ).contiguous()
    second_vectors = block_thomas_shift_solve(
        diagonal, lower, shifts, second_rhs
    )
    second_vectors = torch.nn.functional.normalize(second_vectors, dim=1)
    raw = residual_metrics(first, second_vectors, target)

    # A cheap cluster repair: orthogonalize the selected inverse-iteration
    # subspace, then Rayleigh--Ritz only in the 24-dimensional subspace.
    q, _ = torch.linalg.qr(second_vectors, mode="reduced")
    projected = q.mT @ first @ q
    repaired_values, rotation = torch.linalg.eigh(projected)
    repaired_vectors = q @ rotation
    repaired = residual_metrics(first, repaired_vectors, repaired_values)
    return {
        "n": n,
        "selected_contiguous_eigenvectors": k,
        "inverse_iterations": 2,
        "shift_offset_fraction_of_local_gap": 0.05,
        "raw": raw,
        "qr_rayleigh_ritz_repaired": repaired,
        "repairable": bool(
            repaired["all_finite"]
            and repaired["max_eigen_scaled"] < raw["max_eigen_scaled"]
            and repaired["max_orth_scaled"] < 20.0
        ),
    }


EMPTY_SOURCE = r'''
#include <cuda_runtime.h>
extern "C" __global__ void e665_dependent_empty(unsigned* state) {
  if (blockIdx.x == 0 && threadIdx.x == 0) state[0] += 1u;
}
'''


def empty_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(EMPTY_SOURCE, "e665_dependent_empty"),
        "e665_dependent_empty",
    )


@torch.no_grad()
def queued_launch_time(kernel, count: int) -> float:
    state = torch.zeros(1, device="cuda", dtype=torch.int32)
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(count):
        kernel.launch((1, 1, 1), (32, 1, 1), (state,))
    end.record()
    end.synchronize()
    if int(state.item()) != count:
        raise RuntimeError("dependent launch counter mismatch")
    return float(begin.elapsed_time(end))


@torch.no_grad()
def panel_launch_floor(dense: torch.Tensor) -> dict:
    # Production has one QR, one T build, and four compact-update launches for
    # each of 31 panels: 186 same-stream launches total.
    production_launches = 31 * 6
    kernel = empty_kernel()
    for count in (31, production_launches):
        queued_launch_time(kernel, count)
    launch_samples = {"panel31": [], "graph186": []}
    for repeat in range(32):
        order = (("panel31", 31), ("graph186", production_launches))
        if repeat & 1:
            order = tuple(reversed(order))
        for label, count in order:
            launch_samples[label].append(queued_launch_time(kernel, count))

    # Current full dense-to-band stage on the actual dense20 rows.
    for _ in range(2):
        output = sub.dense_to_band32(
            dense,
            precision="tf32",
            save_panels=True,
            symmetric_update=True,
        )
        del output
    torch.cuda.synchronize()
    stage_samples = []
    for _ in range(16):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = sub.dense_to_band32(
            dense,
            precision="tf32",
            save_panels=True,
            symmetric_update=True,
        )
        end.record()
        end.synchronize()
        stage_samples.append(float(begin.elapsed_time(end)))
        del output
    panel_median = statistics.median(launch_samples["panel31"])
    graph_median = statistics.median(launch_samples["graph186"])
    stage_median = statistics.median(stage_samples)
    return {
        "panels": 31,
        "launches_per_panel": 6,
        "production_launches": production_launches,
        "queued_dependent_launch_samples_ms": launch_samples,
        "queued_panel31_median_ms": panel_median,
        "queued_graph186_median_ms": graph_median,
        "actual_dense20_stage_samples_ms": stage_samples,
        "actual_dense20_stage_median_ms": stage_median,
        "launch_only_fraction_of_stage": graph_median / stage_median,
        "persistent_launch_elimination_upper_saving_ms": graph_median,
        "stage_floor_if_all_launch_cost_vanished_ms": stage_median - graph_median,
        "interpretation": (
            "The launch-only number bounds savings from persistence alone. "
            "Additional gains require arithmetic/data-reuse fusion and are not "
            "licensed by the launch measurement."
        ),
    }


def arithmetic_model(batch: int, shifts: int, blocks: int = 32, block: int = 32):
    # Optimistic dense-block operation count for one RHS and supplied shifts.
    factor = (2.0 / 3.0) * block**3
    triangular_solve = 2.0 * block**2 * (block + 1)
    schur = 2.0 * block**3
    rhs_update_and_back = 4.0 * block**2
    per_shift = blocks * (factor + triangular_solve) + (blocks - 1) * (
        schur + rhs_update_and_back
    )
    return {
        "block_size": block,
        "blocks": blocks,
        "batch": batch,
        "shifts": shifts,
        "optimistic_flops_per_shift_matrix": per_shift,
        "total_optimistic_flops": per_shift * batch * shifts,
        "excluded_work": [
            "block-Sturm eigenvalue localization/bisection",
            "second inverse iteration needed by numerical prototype",
            "full-spectrum cluster orthogonalization/repair",
        ],
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "E665 B32 direct block shift-invert feasibility",
        "expected_submission_sha256": EXPECTED_HASH,
        "go_gate_ms": 20.0,
        "auxiliary_streams": False,
    }
    error = None
    try:
        watchdog(result, "pre")
        result["environment_before"] = environment_audit()
        _, _, dense, band, counts = actual_inputs()
        result["actual_counts"] = counts
        if counts != {
            "declared_seed": DECLARED_SEED,
            "effective_seed": benchmark_input_seed(DECLARED_SEED),
            "exact": 31,
            "dense_reduced": 20,
            "native_band": 11,
        }:
            raise RuntimeError(f"unexpected actual partition {counts}")
        diagonal, lower = block_tridiagonal_parts(band)
        result["small_numerical_prototype"] = small_numerical_prototype(band)

        # Compile/warm the exact same block path on a modest supplied-shift set.
        warm = time_block_solve(diagonal, lower, band, 32)
        print(f"block_solve warm32={warm}", flush=True)
        torch.cuda.empty_cache()
        rows = []
        for shift_count in (128, 512, FULL_SHIFTS):
            watchdog(result, f"block_solve_{shift_count}_before")
            row = time_block_solve(diagonal, lower, band, shift_count)
            rows.append(row)
            print(f"block_solve row={row}", flush=True)
            torch.cuda.empty_cache()
        result["block_shift_invert_core"] = {
            "warmup32": warm,
            "measurements": rows,
            "full1024_supplied_shift_ms": rows[-1]["elapsed_ms"],
            "arithmetic_model": arithmetic_model(band.shape[0], FULL_SHIFTS),
            "scope": (
                "Measured full-spectrum vector formation for supplied shifts; "
                "eigenvalue search and repair deliberately excluded."
            ),
        }
        full_ms = rows[-1]["elapsed_ms"]
        small_ok = result["small_numerical_prototype"]["repairable"]
        direct_go = bool(full_ms < 20.0 and small_ok)
        result["direct_band_gate"] = {
            "timing_under_20ms": full_ms < 20.0,
            "small_output_repairable": small_ok,
            "passed": direct_go,
        }
        watchdog(result, "mid")
        if direct_go:
            result["decision"] = "GO_DIRECT_BAND_NEXT_PROTOTYPE"
        else:
            result["dense_to_band_persistent_bound"] = panel_launch_floor(dense)
            reduction_ms = result["dense_to_band_persistent_bound"][
                "actual_dense20_stage_median_ms"
            ]
            result["direct_band_gate"][
                "measured_reduction_plus_vector_formation_ms"
            ] = reduction_ms + full_ms
            result["direct_band_gate"][
                "complete_projection_under_20ms"
            ] = reduction_ms + full_ms < 20.0
            result["direct_band_gate"]["lower_bound_scope"] = (
                "Actual dense20 B32 reduction plus one measured exact31 "
                "block-Thomas vector solve with supplied shifts. Eigenvalue "
                "search, the second inverse iteration demonstrated by the "
                "small prototype, and full-spectrum repair are excluded."
            )
            result["decision"] = "NO_GO_DIRECT_BAND_SHIFT_INVERT"
        watchdog(result, "post")
        result["environment_after"] = environment_audit()
    except Exception as exc:
        error = exc
        result["decision"] = "ABORT"
        result["error"] = f"{type(exc).__name__}: {exc}"
        print(result["error"], flush=True)
    finally:
        result["submission_sha256_at_write"] = source_hash()
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({
            "decision": result["decision"],
            "full1024_supplied_shift_ms": result.get("block_shift_invert_core", {}).get("full1024_supplied_shift_ms"),
            "small_repairable": result.get("small_numerical_prototype", {}).get("repairable"),
            "panel_bound": result.get("dense_to_band_persistent_bound", {}),
            "hash": result["submission_sha256_at_write"],
        }, indent=2), flush=True)
    if error is not None:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
