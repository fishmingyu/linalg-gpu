"""E433: overlap mixed512's largest non-spectrum branch with other groups.

Research-only: the production scheduler and every numerical solver remain
unchanged.  The actual band51 packed-exact group is enqueued on a dedicated
CUDA stream while the default stream executes the other route groups.  Both
streams join before the existing scatter.  The script records actual branch
counts, cold-L2 CUDA-event stage medians, official correctness, and a paired
full-parent gate of at least three percent.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import json
from pathlib import Path
import statistics
from typing import Any, Callable, Iterator

import torch
import triton

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
DECLARED_SEED = 770001
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
ROUTE_NAMES = (
    "lowrank",
    "unknown",
    "spectrum",
    "band",
    "dense",
    "repeated",
    "clustered",
    "psd",
    "rowscale",
)


def event_elapsed(call: Callable[[], Any]) -> tuple[float, Any]:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = call()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end), output


def timed(
    call: Callable[[], Any], repeats: int, warmup: int = 2
) -> dict[str, Any]:
    for _ in range(warmup):
        output = call()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        duration, output = event_elapsed(call)
        samples.append(duration)
        del output
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


def paired(
    production: Callable[[], Any],
    candidate: Callable[[], Any],
    pairs: int,
) -> dict[str, Any]:
    for call in (production, candidate, candidate, production):
        output = call()
        del output
    torch.cuda.synchronize()
    samples: dict[str, list[float]] = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = ("production", "candidate") if pair % 2 == 0 else (
            "candidate",
            "production",
        )
        local = {}
        for name in order:
            duration, output = event_elapsed(
                production if name == "production" else candidate
            )
            samples[name].append(duration)
            local[name] = duration
            del output
        deltas.append(local["candidate"] - local["production"])
    production_ms = statistics.median(samples["production"])
    candidate_ms = statistics.median(samples["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": production_ms,
        "candidate_median_ms": candidate_ms,
        "speedup": production_ms / candidate_ms,
        "median_paired_delta_ms": statistics.median(deltas),
        "candidate_faster_pairs": sum(delta < 0 for delta in deltas),
        "samples_ms": samples,
        "cold_l2_each_call": True,
    }


@torch.no_grad()
def pack_routes(data: torch.Tensor, stats: torch.Tensor) -> dict[str, Any]:
    batch = data.shape[0]
    route_ids = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts_device = torch.zeros((9,), device=data.device, dtype=torch.int32)
    sub._e185_mixed512_route_ids_kernel[(1,)](
        stats,
        route_ids,
        counts_device,
        batch=batch,
        BLOCK=triton.next_power_of_2(batch),
        num_warps=8,
        num_stages=1,
    )
    _, order = torch.sort(route_ids)
    packed = data.index_select(0, order)
    counts = [int(value) for value in counts_device.cpu().tolist()]
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    groups = [packed[starts[i] : starts[i + 1]] for i in range(9)]
    return {
        "route_ids": route_ids,
        "counts_device": counts_device,
        "counts": counts,
        "starts": starts,
        "order": order,
        "packed": packed,
        "groups": groups,
    }


@torch.no_grad()
def solve_nonband_head(
    groups: list[torch.Tensor], data: torch.Tensor
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    n = data.shape[-1]
    (
        lowrank_input,
        unknown_input,
        spectrum_input,
        _,
        dense_input,
        _,
        _,
        _,
        _,
    ) = groups
    if unknown_input.shape[0]:
        raise RuntimeError("E433 actual input unexpectedly has unknown rows")

    previous_precision = torch.get_float32_matmul_precision()
    lowrank_output = (
        sub._e212_mixed_lowrank512(lowrank_input)
        if lowrank_input.shape[0]
        else (lowrank_input, data.new_empty((0, n)))
    )
    # Spectrum is deliberately called unchanged; E433 does not refine it.
    spectrum_output = (
        sub._e211_mixed_spectrum512(spectrum_input)
        if spectrum_input.shape[0]
        else (spectrum_input, data.new_empty((0, n)))
    )
    dense_output = (
        sub.mixed_dense_fast(
            dense_input, hybrid_solver=sub.hybrid_eigh_512
        )
        if dense_input.shape[0]
        else (dense_input, data.new_empty((0, n)))
    )
    torch.set_float32_matmul_precision(previous_precision)
    return {
        "lowrank": lowrank_output,
        "spectrum": spectrum_output,
        "dense": dense_output,
    }


@torch.no_grad()
def solve_nonband_tail(
    groups: list[torch.Tensor], data: torch.Tensor
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    n = data.shape[-1]
    repeated_input = groups[5]
    clustered_input = groups[6]
    psd_input = groups[7]
    rowscale_input = groups[8]
    repeated_output = (
        sub.mixed_repeated_krylov_eigh(repeated_input, seed_width=76)
        if repeated_input.shape[0]
        else (repeated_input, data.new_empty((0, n)))
    )
    clustered_output = (
        sub._clustered512_eigh_qr(clustered_input)
        if clustered_input.shape[0]
        else (clustered_input, data.new_empty((0, n)))
    )
    if psd_input.shape[0] and rowscale_input.shape[0]:
        psd_output, rowscale_output = sub.mixed_psd_rowscale_fused(
            psd_input, rowscale_input, qr_module=None
        )
        rowscale_output = sub._mixed512_rowscale_input_guard(
            rowscale_input, rowscale_output[0], rowscale_output[1]
        )
    else:
        raise RuntimeError("E433 actual input requires both PSD and rowscale")
    return {
        "repeated": repeated_output,
        "clustered": clustered_output,
        "psd": psd_output,
        "rowscale": rowscale_output,
    }


@torch.no_grad()
def grouped_band_overlap_scheduler(
    data: torch.Tensor,
    stats: torch.Tensor,
    band_stream: torch.cuda.Stream,
    trace: dict[str, Any] | None = None,
):
    batch, n, _ = data.shape
    packed = pack_routes(data, stats)
    counts = packed["counts"]
    starts = packed["starts"]
    order = packed["order"]
    groups = packed["groups"]
    if counts[1] != 0:
        raise RuntimeError("E433 only prototypes the actual unknown=0 batch")

    current = torch.cuda.current_stream()
    band_stream.wait_stream(current)
    band_begin = torch.cuda.Event(enable_timing=True) if trace is not None else None
    band_end = torch.cuda.Event(enable_timing=True) if trace is not None else None
    with torch.cuda.stream(band_stream):
        if band_begin is not None:
            band_begin.record()
        dense_exact_output, band_output = sub._mixed512_owned_exact_packed(
            groups[1], groups[3], counts[1]
        )
        if band_end is not None:
            band_end.record()

    nonband_begin = torch.cuda.Event(enable_timing=True) if trace is not None else None
    nonband_end = torch.cuda.Event(enable_timing=True) if trace is not None else None
    if nonband_begin is not None:
        nonband_begin.record(current)
    outputs = solve_nonband_head(groups, data)
    outputs.update(solve_nonband_tail(groups, data))
    if nonband_end is not None:
        nonband_end.record(current)
    current.wait_stream(band_stream)

    vectors = torch.empty_like(data)
    values = torch.empty((batch, n), device=data.device, dtype=data.dtype)
    routed_outputs = (
        (0, starts[1], outputs["lowrank"]),
        (starts[1], starts[2], dense_exact_output),
        (starts[2], starts[3], outputs["spectrum"]),
        (starts[3], starts[4], band_output),
        (starts[4], starts[5], outputs["dense"]),
        (starts[5], starts[6], outputs["repeated"]),
        (starts[6], starts[7], outputs["clustered"]),
        (starts[7], starts[8], outputs["psd"]),
        (starts[8], starts[9], outputs["rowscale"]),
    )
    for begin, end, output in routed_outputs:
        destination = order[begin:end]
        vectors[destination] = output[0]
        values[destination] = output[1]

    if trace is not None:
        trace.update(
            {
                "band_begin": band_begin,
                "band_end": band_end,
                "nonband_begin": nonband_begin,
                "nonband_end": nonband_end,
            }
        )
    return vectors, values


@contextlib.contextmanager
def patched_scheduler(
    band_stream: torch.cuda.Stream,
    trace: dict[str, Any] | None = None,
) -> Iterator[None]:
    original = sub._mixed512_eigh_scheduled

    def replacement(data: torch.Tensor, stats: torch.Tensor):
        return grouped_band_overlap_scheduler(
            data, stats, band_stream, trace=trace
        )

    sub._mixed512_eigh_scheduled = replacement
    try:
        yield
    finally:
        sub._mixed512_eigh_scheduled = original


@contextlib.contextmanager
def stream_aware_fast_cuda_launch() -> Iterator[None]:
    """Make submission's raw-driver kernels honor torch's current stream.

    Production passes a null stream to ``cuLaunchKernel``.  That is correct
    for its single-stream scheduler, but would silently send the band kernels
    back to the legacy default stream inside our auxiliary-stream prototype.
    """
    kernel_class = sub._FastCUDAKernel
    original = kernel_class.launch

    def launch(self, grid, block, args, shared_mem: int = 0) -> None:
        if self._closed:
            raise RuntimeError("Kernel has been unloaded")
        self._ensure_dynamic_smem_opt_in(int(shared_mem))
        packed = sub._fast_pack_args(args)
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        error = sub._fast_ctypes_driver().cuLaunchKernel(
            self._func,
            int(grid[0]),
            int(grid[1]),
            int(grid[2]),
            int(block[0]),
            int(block[1]),
            int(block[2]),
            int(shared_mem),
            stream,
            packed,
            None,
        )
        sub._fast_check(
            error, f"cuLaunchKernel failed for {self._func_name}"
        )

    kernel_class.launch = launch
    try:
        yield
    finally:
        kernel_class.launch = original


@torch.no_grad()
def candidate_parent(
    data: torch.Tensor,
    band_stream: torch.cuda.Stream,
    trace: dict[str, Any] | None = None,
):
    with stream_aware_fast_cuda_launch():
        with patched_scheduler(band_stream, trace):
            return sub.custom_kernel(data)


@torch.no_grad()
def route_stage_profile(
    data: torch.Tensor,
    stats: torch.Tensor,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    packed = pack_routes(data, stats)
    groups = packed["groups"]
    counts = packed["counts"]
    empty_values = lambda matrix: data.new_empty((matrix.shape[0], 512))

    calls: dict[str, Callable[[], Any]] = {
        "band_packed_exact": lambda: sub._mixed512_owned_exact_packed(
            groups[1], groups[3], counts[1]
        ),
        "lowrank": lambda: sub._e212_mixed_lowrank512(groups[0]),
        "spectrum_unchanged": lambda: sub._e211_mixed_spectrum512(groups[2]),
        "dense": lambda: sub.mixed_dense_fast(
            groups[4], hybrid_solver=sub.hybrid_eigh_512
        ),
        "repeated": lambda: sub.mixed_repeated_krylov_eigh(
            groups[5], seed_width=76
        ),
        "clustered": lambda: sub._clustered512_eigh_qr(groups[6]),
        "psd_rowscale_fused_and_guard": lambda: (
            lambda pair: (
                pair[0],
                sub._mixed512_rowscale_input_guard(
                    groups[8], pair[1][0], pair[1][1]
                ),
            )
        )(sub.mixed_psd_rowscale_fused(groups[7], groups[8], qr_module=None)),
    }
    profile = {name: timed(call, repeats) for name, call in calls.items()}

    band = groups[3]
    tri, reflectors = sub._e214_band32_to_tridiagonal_n512(band)
    vectors = torch.empty_like(band)
    values = torch.empty((band.shape[0], 512), device=band.device)
    workspace = torch.empty_like(band)
    sub._e187_mixed_tridiag24_kernel().launch(
        (band.shape[0], 1, 1),
        (512, 1, 1),
        (tri, vectors, values, workspace),
    )
    repaired = sub._band16_repair_twisted512(
        vectors, values, gap=1.0e-4
    )

    def tridiagonal_solve():
        local_vectors = torch.empty_like(band)
        local_values = torch.empty_like(values)
        local_workspace = torch.empty_like(band)
        sub._e187_mixed_tridiag24_kernel().launch(
            (band.shape[0], 1, 1),
            (512, 1, 1),
            (tri, local_vectors, local_values, local_workspace),
        )
        return local_vectors, local_values

    band_detail = {
        "b32_to_tridiagonal": timed(
            lambda: sub._e214_band32_to_tridiagonal_n512(band), repeats
        ),
        "tridiagonal_solve": timed(tridiagonal_solve, repeats),
        "adjacent_repair": timed(
            lambda: sub._band16_repair_twisted512(
                vectors, values, gap=1.0e-4
            ),
            repeats,
        ),
        "sparse_wy_replay": timed(
            lambda: sub._e243_band32_sparse_wy_replay(
                repaired.clone(), reflectors
            ),
            repeats,
        ),
    }
    return {
        "counts": dict(zip(ROUTE_NAMES, counts)),
        "route_solver_gpu": profile,
        "largest_non_spectrum_route": max(
            (name for name in profile if name != "spectrum_unchanged"),
            key=lambda name: profile[name]["median_ms"],
        ),
    }, band_detail


@torch.no_grad()
def evaluate(pairs: int, profile_repeats: int) -> dict[str, Any]:
    data = generate_input(640, 512, 2, ACTUAL_SEED, "mixed")
    _, stats = sub._e154_fused_n512_route(data)
    band_stream = torch.cuda.Stream(device=data.device)

    production_output = sub.custom_kernel(data)
    candidate_output = candidate_parent(data, band_stream)
    torch.cuda.synchronize()
    production_check = check_implementation(data, production_output)
    candidate_check = check_implementation(data, candidate_output)
    del production_output, candidate_output

    stage_profile, band_detail = route_stage_profile(
        data, stats, profile_repeats
    )

    trace: dict[str, Any] = {}
    trace_begin = torch.cuda.Event(enable_timing=True)
    trace_end = torch.cuda.Event(enable_timing=True)
    trace_begin.record()
    traced_output = candidate_parent(data, band_stream, trace)
    trace_end.record()
    trace_end.synchronize()
    overlap_trace = {
        "candidate_parent_gpu_ms": trace_begin.elapsed_time(trace_end),
        "band_stream_gpu_ms": trace["band_begin"].elapsed_time(
            trace["band_end"]
        ),
        "default_nonband_gpu_ms": trace["nonband_begin"].elapsed_time(
            trace["nonband_end"]
        ),
            "joined_before_scatter": True,
            "raw_driver_kernels_honor_current_stream": True,
    }
    del traced_output

    parent_timing = paired(
        lambda: sub.custom_kernel(data),
        lambda: candidate_parent(data, band_stream),
        pairs,
    )
    gate = bool(candidate_check[0] and parent_timing["speedup"] >= 1.03)
    return {
        "device": torch.cuda.get_device_name(),
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "input": {"batch": 640, "n": 512, "cond": 2, "case": "mixed"},
        "branch_and_stage_profile": stage_profile,
        "band_stage_detail": band_detail,
        "candidate": {
            "kind": "grouped immediate-band concurrent stream overlap",
            "changed_group": "band packed-exact only",
            "band_launch_after": [],
            "spectrum_solver_changed": False,
            "all_solver_math_unchanged": True,
            "overlap_trace": overlap_trace,
        },
        "checker": {
            "production": {
                "passed": bool(production_check[0]),
                "message": production_check[1],
            },
            "candidate": {
                "passed": bool(candidate_check[0]),
                "message": candidate_check[1],
            },
        },
        "parent_ab": parent_timing,
        "gate": {
            "required_parent_speedup": 1.03,
            "checker_passed": bool(candidate_check[0]),
            "observed_parent_speedup": parent_timing["speedup"],
            "promote": gate,
        },
        "decision": "promote" if gate else "close",
        "submission_modified": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=16)
    parser.add_argument("--profile-repeats", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "e433_mixed512_grouped_band_overlap.json",
    )
    args = parser.parse_args()
    if args.pairs < 12:
        raise ValueError("E433 requires at least 12 parent AB/BA pairs")
    if args.profile_repeats < 5:
        raise ValueError("E433 requires at least five stage repeats")
    result = evaluate(args.pairs, args.profile_repeats)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
