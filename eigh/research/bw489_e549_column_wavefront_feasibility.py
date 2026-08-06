"""E549 column-wavefront / blocked-bulge feasibility audit.

Research only.  This script derives uniquely named, column-range kernels from
the frozen production CUDA source.  It does not edit ``submission.py`` and it
uses only the default CUDA stream.

The range kernels serve two purposes:

* prove that a completed column is a valid checkpoint by composing [0, 32)
  and [32, 64) and comparing it with [0, 64);
* falsify the tempting "columns farther apart than B are independent" model
  by applying columns 0 and 64 in both orders.  Each complete column transform
  reaches the matrix tail, so the two orders need not commute.

The remaining dependency/work model is emitted with the timings so a future
CUDA tile-wavefront implementation has a concrete target.  No Triton kernel is
involved in the 26 ms chase stage.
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
from research.b200_band32_safe_quad import safe_source
from utils import clear_l2_cache


EXPECTED_HASH = "b1430d2f008f87e4001a207d3de4674ab648c4580322708f0cb6e62a735900fb"
RESULT_PATH = ROOT / "results/bw489_e549_column_wavefront_feasibility.json"
DECLARED_SEED = 770002
LIMITS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 768, 1022)
REPEATS = 8
SEGMENT_PAIRS = 16
COMPONENT_PAIRS = 16


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def foreign_processes(uuid: str):
    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        capture_output=True,
    )
    rows = []
    for line in completed.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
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
def actual_common_band():
    data = generate_input(
        60,
        1024,
        2,
        benchmark_input_seed(DECLARED_SEED),
        "mixed",
    )
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    native_input = exact[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense, precision="tf32", save_panels=False
    )
    return torch.cat((reduced, native_input), dim=0), {
        "exact": int(exact.shape[0]),
        "dense_reduced": int(dense.shape[0]),
        "native_band": int(native_input.shape[0]),
    }


def range_source(start: int, end: int, name: str) -> str:
    source = safe_source(name, quad=True)
    loop = "    for (int output_column = 0; output_column < n - 2; ++output_column) {"
    replacement = (
        f"    for (int output_column = {start}; output_column < {end}; "
        "++output_column) {"
    )
    if source.count(loop) != 1:
        raise RuntimeError("production output-column loop changed")
    return source.replace(loop, replacement, 1)


def chain_only_source(name: str) -> str:
    source = range_source(0, 1022, name)
    update_loop = (
        "        for (int block_wave = rank; block_wave < block_count; "
    )
    start = source.index(update_loop)
    end = source.rindex("        cluster.sync();")
    return source[:start] + source[end:]


@functools.cache
def range_kernel(start: int, end: int):
    name = f"bw489_e549_range_{start}_{end}"
    source = range_source(start, end, name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@functools.cache
def chain_only_kernel():
    name = "bw489_e549_chain_only_all4"
    source = chain_only_source(name)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def launch_range_(
    matrix: torch.Tensor,
    start: int,
    end: int,
    reflectors: torch.Tensor | None = None,
):
    if reflectors is None:
        reflectors = torch.empty(
            (matrix.shape[0], 1024, 32, 64),
            device=matrix.device,
            dtype=torch.float32,
        )
    range_kernel(start, end).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (matrix, reflectors),
    )
    return matrix, reflectors


@torch.no_grad()
def run_range(matrix: torch.Tensor, start: int, end: int):
    output = matrix.clone()
    return launch_range_(output, start, end)


@torch.no_grad()
def run_chain_only(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    chain_only_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function) -> float:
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


def block_count(column: int) -> int:
    remaining = 1024 - column - 2
    return (remaining + 31) // 32


def work_through(end: int):
    blocks = sum(block_count(column) for column in range(end))
    return {
        "columns": end,
        "reflectors": blocks,
        "diagonal_tiles": blocks,
        "cross_tiles": sum(
            max(0, block_count(column) - 1) for column in range(end)
        ),
    }


def difference(left: torch.Tensor, right: torch.Tensor):
    delta = (left - right).abs()
    return {
        "bitwise_equal": bool(torch.equal(left, right)),
        "max_abs": float(delta.amax().item()),
        "different_elements": int(torch.count_nonzero(left != right).item()),
    }


@torch.no_grad()
def run_composed_64(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    launch_range_(output, 0, 32, reflectors)
    launch_range_(output, 32, 64, reflectors)
    return output, reflectors


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("audit must run on the default CUDA stream")
    properties = torch.cuda.get_device_properties(device)
    outsiders = foreign_processes(str(properties.uuid))
    if outsiders:
        raise RuntimeError(f"assigned GPU is not exclusive: {outsiders}")

    band, counts = actual_common_band()

    # Compile/warm every range.  The full-range clone must reproduce the
    # production chase exactly, including reflector storage.
    for limit in LIMITS:
        output = run_range(band, 0, limit)
        del output
    production = sub._e549_band32_to_tridiagonal_n1024(band)
    full_range = run_range(band, 0, 1022)
    torch.cuda.synchronize()
    full_equivalence = {
        "matrix": difference(production[0], full_range[0]),
        "reflectors": difference(production[1], full_range[1]),
    }
    del production, full_range

    timings = {}
    for repeat in range(REPEATS):
        order = LIMITS if repeat % 2 == 0 else tuple(reversed(LIMITS))
        for limit in order:
            value = timed(lambda limit=limit: run_range(band, 0, limit))
            timings.setdefault(str(limit), []).append(value)
        print(f"repeat={repeat + 1:02d}/{REPEATS}", flush=True)
    medians = {
        limit: statistics.median(values) for limit, values in timings.items()
    }

    # A completed-column boundary is a legal checkpoint.  This is the minimum
    # segment prototype: the second kernel resumes at column 32 and must be
    # exactly equivalent to one [0, 64) kernel.
    direct64, _ = run_range(band, 0, 64)
    composed64 = band.clone()
    first_reflectors = torch.empty(
        (band.shape[0], 1024, 32, 64), device=band.device, dtype=torch.float32
    )
    second_reflectors = torch.empty_like(first_reflectors)
    launch_range_(composed64, 0, 32, first_reflectors)
    launch_range_(composed64, 32, 64, second_reflectors)
    torch.cuda.synchronize()
    checkpoint_equivalence = difference(direct64, composed64)
    del direct64, composed64, first_reflectors, second_reflectors

    for function in (
        lambda: run_range(band, 0, 64),
        lambda: run_composed_64(band),
    ):
        output = function()
        del output
    torch.cuda.synchronize()
    segment_samples = {"direct_0_64": [], "composed_0_32_64": []}
    segment_overheads = []
    for pair in range(SEGMENT_PAIRS):
        order = (
            ("direct_0_64", "composed_0_32_64")
            if pair % 2 == 0
            else ("composed_0_32_64", "direct_0_64")
        )
        local = {}
        for label in order:
            function = (
                (lambda: run_range(band, 0, 64))
                if label == "direct_0_64"
                else (lambda: run_composed_64(band))
            )
            local[label] = timed(function)
            segment_samples[label].append(local[label])
        segment_overheads.append(
            local["composed_0_32_64"] - local["direct_0_64"]
        )
    segment_prototype_timing = {
        "pairs": SEGMENT_PAIRS,
        "samples_ms": segment_samples,
        "direct_median_ms": statistics.median(
            segment_samples["direct_0_64"]
        ),
        "composed_median_ms": statistics.median(
            segment_samples["composed_0_32_64"]
        ),
        "extra_kernel_paired_overhead_median_ms": statistics.median(
            segment_overheads
        ),
    }

    for function in (
        lambda: run_range(band, 0, 1022),
        lambda: run_chain_only(band),
    ):
        output = function()
        del output
    torch.cuda.synchronize()
    component_samples = {"complete": [], "chain_only": []}
    paired_component_gaps = []
    for pair in range(COMPONENT_PAIRS):
        order = (
            ("complete", "chain_only")
            if pair % 2 == 0
            else ("chain_only", "complete")
        )
        local = {}
        for label in order:
            function = (
                (lambda: run_range(band, 0, 1022))
                if label == "complete"
                else (lambda: run_chain_only(band))
            )
            local[label] = timed(function)
            component_samples[label].append(local[label])
        paired_component_gaps.append(local["complete"] - local["chain_only"])
    complete_median = statistics.median(component_samples["complete"])
    chain_median = statistics.median(component_samples["chain_only"])
    inferred_update = complete_median - chain_median
    component_bound = {
        "pairs": COMPONENT_PAIRS,
        "samples_ms": component_samples,
        "complete_median_ms": complete_median,
        "chain_only_median_ms": chain_median,
        "inferred_post_chain_update_ms": inferred_update,
        "paired_complete_minus_chain_median_ms": statistics.median(
            paired_component_gaps
        ),
        "perfect_overlap_lower_bound_ms": max(chain_median, inferred_update),
        "perfect_overlap_optimistic_saving_ms": (
            complete_median - max(chain_median, inferred_update)
        ),
        "caveat": (
            "chain-only preserves arithmetic work but not valid later-column "
            "reflectors because it omits matrix updates; this is an optimistic "
            "component bound, not a candidate"
        ),
    }

    # Full-column transforms 0 and 64 both update the trailing [65:, 65:]
    # region.  Reversing them is a deterministic commutativity test; a mismatch
    # proves that distance > B alone does not authorize parallel mutation.
    forward = band.clone()
    launch_range_(forward, 0, 1)
    launch_range_(forward, 64, 65)
    reverse = band.clone()
    launch_range_(reverse, 64, 65)
    launch_range_(reverse, 0, 1)
    torch.cuda.synchronize()
    noncommutativity = {
        "whole_matrix": difference(forward, reverse),
        "shared_tail_65": difference(forward[:, 65:, 65:], reverse[:, 65:, 65:]),
        "column_distance": 64,
        "bandwidth": 32,
    }
    del forward, reverse

    work = {str(limit): work_through(limit) for limit in LIMITS}
    full_work = work_through(1022)
    result = {
        "experiment": "BW489_E549_column_wavefront_feasibility",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": properties.name,
            "uuid": str(properties.uuid),
            "default_stream_verified": True,
        },
        "actual_counts": counts,
        "full_source_equivalence": full_equivalence,
        "segment_checkpoint_0_32_64": checkpoint_equivalence,
        "segment_prototype_timing": segment_prototype_timing,
        "chain_update_component_bound": component_bound,
        "distance_gt_band_commutativity_test": noncommutativity,
        "cumulative_range_samples_ms": timings,
        "cumulative_range_medians_ms": medians,
        "cumulative_work": work,
        "full_work": full_work,
        "dependency_model": {
            "notation": (
                "P(c,k) constructs reflector k for output column c; U(c,k) "
                "updates diagonal tile k and cross tile (k,k+1)"
            ),
            "same_column": (
                "P(c,k+1) reads old C(c,k), so U(c,k) must wait for "
                "P(c,k+1); U(c,k) tiles are otherwise disjoint within c"
            ),
            "next_column": (
                "P(c+1,k) uses shifted tiles spanning U(c,k-1) and U(c,k), "
                "so both predecessor updates must be visible"
            ),
            "lookahead_hazard": (
                "U(c+1,k-1) touches the boundary consumed by P(c,k+2); a "
                "correct inter-column pipeline therefore needs two-block "
                "lookahead, not merely early v0 publication"
            ),
            "whole_column_support": (
                "Q_c is block diagonal only over [c+1,n), but its block chain "
                "covers that whole trailing interval. Q_c and Q_d therefore "
                "overlap for every c<d<n-2 even when d-c>B"
            ),
        },
        "implementation_model": {
            "naive_parallel_columns": "NO_GO: overlapping noncommuting writes",
            "tile_wavefront": (
                "FEASIBLE CUDA rewrite: persistent per-matrix cluster, keep "
                "P/U nodes and two-block lookahead in shared/DSM, schedule only "
                "disjoint 64-row footprints concurrently"
            ),
            "compact_wy_panel": (
                "FEASIBLE only as blocked bulge chasing: build a p-column panel "
                "serially inside a B+p lookahead window, compose its local "
                "reflectors, then tensor-core batch the far tile updates"
            ),
            "triton_boundary": (
                "The chase is already CUDA. Required primitives are persistent "
                "cluster scheduling, DSM/mbarrier, and strict in-place ordering; "
                "porting unrelated Triton kernels cannot remove this stage"
            ),
            "target": "must save at least 3.0 ms from the isolated chase",
        },
        "auxiliary_streams": False,
    }
    assert_hash("finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
