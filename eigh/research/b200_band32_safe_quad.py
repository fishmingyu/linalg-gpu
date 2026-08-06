"""Race-free B200 schedule study for the E549 n1024 band-32 chase.

This file is deliberately research-only.  It derives uniquely named CUDA
kernels from the frozen production source and monkey-patches the Python call
site only while a candidate is being measured.  ``submission.py`` is never
edited.

The production cluster kernel has a missing happens-before edge: all four
CTAs redundantly construct their private reflector chain from the same global
matrix, but a fast CTA may start the in-place tile-update phase while a slow
CTA is still reading those tiles for its chain.  The safe schedules insert a
uniform cluster barrier after the complete chain and before any in-place
update.  The column-final cluster barrier already protects the next column.

After that edge is repaired, blocks within one column are independent:

* owner(block) = block % 4;
* block b writes only D_b and the two copies of C_(b,b+1);
* no other block writes those addresses;
* the next consumer is the following output column, after the existing
  column-final cluster barrier.

Therefore one CTA may safely update b, b+4, b+8, b+12 concurrently, provided
each subgroup has private projection/scalar shared state and all CTA barriers
remain converged.  This is the ``safe_quad`` candidate below.
"""

from __future__ import annotations

import contextlib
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


EXPECTED_HASH = "1e74590132214c65ea77f12877abc90bb7f82a85ea92b8a73833166b9b2f69a8"
RESULT_PATH = ROOT / "results/b200_band32_safe_quad.json"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
STABILITY_TRIALS = 12
STAGE_PAIRS = 24
PARENT_PAIRS = 32
SAFE_BASE_NAME = "research_b200_e549_band32_n1024_cluster4_chainbarrier"
SAFE_QUAD_NAME = "research_b200_e549_band32_n1024_cluster4_chainbarrier_quad"
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage: str) -> None:
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


def production_source(name: str) -> str:
    return (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 4;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, name)
    )


def safe_source(name: str, *, quad: bool) -> str:
    source = production_source(name)
    marker = "        // Only rank 0 owns the prefix row/column.\n"
    if source.count(marker) != 1:
        raise RuntimeError("reflector-chain/update boundary changed")
    # Every CTA executes the same chain loop and reaches this barrier.  It is
    # the release/acquire edge from all old-tile reads to every in-place tile
    # write in the cluster.
    source = source.replace(marker, "        cluster.sync();\n\n" + marker, 1)
    if not quad:
        return source

    source = source.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[4][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[4][storage_band];",
    ).replace(
        "__shared__ float scalar;",
        "__shared__ float scalar[4];",
    )
    header = "        for (int block = rank; block < block_count; block += 4) {"
    if source.count(header) != 1:
        raise RuntimeError("owned block loop changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 13 < block_count ? 16 : 4)) {\n"
        "            const bool quad = block_wave + 13 < block_count;\n"
        "            const int subgroup = quad ? (warp >> 3) : 0;\n"
        "            const int local_warp = quad ? (warp & 7) : warp;\n"
        "            const int local_warps = quad ? 8 : warps;\n"
        "            const int block = block_wave + subgroup * 4;",
    )
    segment = segment.replace(
        "for (int row = warp; row < length; row += warps)",
        "for (int row = local_warp; row < length; row += local_warps)",
    ).replace(
        "for (int row = warp; row < next_length; row += warps)",
        "for (int row = local_warp; row < next_length; row += local_warps)",
    ).replace(
        "if (warp == 0)", "if (local_warp == 0)"
    ).replace(
        "right_projection[", "right_projection[subgroup]["
    ).replace(
        "left_projection[", "left_projection[subgroup]["
    ).replace(
        "if (lane == 0) scalar = projection;",
        "if (lane == 0) scalar[subgroup] = projection;",
    ).replace(
        "const float diagonal_scalar = scalar;",
        "const float diagonal_scalar = scalar[subgroup];",
    ).replace(
        "if (lane == 0) scalar = cross;",
        "if (lane == 0) scalar[subgroup] = cross;",
    ).replace(
        "const float cross_scalar = scalar;",
        "const float cross_scalar = scalar[subgroup];",
    )
    return source[:start] + segment + source[end:]


@functools.cache
def research_kernel(kind: str):
    if kind == "safe_base":
        name, quad = SAFE_BASE_NAME, False
    elif kind == "safe_quad":
        name, quad = SAFE_QUAD_NAME, True
    else:
        raise ValueError(kind)
    source = safe_source(name, quad=quad)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def research_chase(matrix: torch.Tensor, kind: str):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    research_kernel(kind).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def safe_quad_chase(matrix: torch.Tensor):
    return research_chase(matrix, "safe_quad")


@contextlib.contextmanager
def patched_candidate(enabled: bool):
    sub._e549_band32_to_tridiagonal_n1024 = (
        safe_quad_chase if enabled else ORIGINAL_CHASE
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched_candidate(candidate):
        return sub.custom_kernel(data)


def matrix_for(declared_seed: int):
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared_seed), "mixed"
    )


def exact_mask(data: torch.Tensor):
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
        dense, precision="tf32", save_panels=False
    )
    return torch.cat((reduced, native_input), dim=0), native


def timed_once(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def strict_pairs(production, candidate, pairs: int, label: str):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    orders = []
    for pair_index in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair_index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        orders.append(",".join(name for name, _ in order))
        for name, function in order:
            local[name] = timed_once(function)
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={pair_index + 1:02d}/{pairs} "
            f"prod={local['production']:.6f} cand={local['candidate']:.6f} "
            f"saving={saving:+.6f}",
            flush=True,
        )
    production_median = statistics.median(samples["production"])
    candidate_median = statistics.median(samples["candidate"])
    paired_saving = statistics.median(savings)
    return {
        "pairs": pairs,
        "orders": orders,
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
        "production_median_ms": production_median,
        "candidate_median_ms": candidate_median,
        "paired_saving_median_ms": paired_saving,
        "paired_reduction_fraction": paired_saving / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
    }


def equality(left, right):
    return {
        "tridiagonal_bitwise_equal": bool(torch.equal(left[0], right[0])),
        "reflectors_bitwise_equal": bool(torch.equal(left[1], right[1])),
        "tridiagonal_max_abs": float((left[0] - right[0]).abs().amax().item()),
        "reflectors_max_abs": float((left[1] - right[1]).abs().amax().item()),
    }


@torch.no_grad()
def stability(band: torch.Tensor):
    reference = research_chase(band, "safe_base")
    rows = []
    for trial in range(STABILITY_TRIALS):
        safe_base = research_chase(band, "safe_base")
        safe_quad = research_chase(band, "safe_quad")
        unsafe_production = ORIGINAL_CHASE(band)
        torch.cuda.synchronize()
        row = {
            "trial": trial,
            "safe_base_vs_reference": equality(safe_base, reference),
            "safe_quad_vs_reference": equality(safe_quad, reference),
            "unsafe_production_vs_reference": equality(
                unsafe_production, reference
            ),
        }
        rows.append(row)
        print(f"stability trial={trial + 1:02d}/{STABILITY_TRIALS} {row}", flush=True)
        del safe_base, safe_quad, unsafe_production
    del reference
    return rows


@torch.no_grad()
def parent_checks(data: torch.Tensor):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    checks = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
    }
    del production, candidate
    return checks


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
        fields = [item.strip() for item in line.split(",")]
        if len(fields) >= 3 and fields[1] == uuid and int(fields[0]) != os.getpid():
            rows.append(fields)
    return rows


def all_bitwise(rows, key: str) -> bool:
    return all(
        row[key]["tridiagonal_bitwise_equal"]
        and row[key]["reflectors_bitwise_equal"]
        for row in rows
    )


@torch.no_grad()
def main():
    assert_hash("start")
    device = torch.cuda.current_device()
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("not on default CUDA queue")
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")

    result = {
        "experiment": "B200_band32_safe_quad",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": None,
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_queue_verified": True,
        },
        "foreign_gpu_processes_before": foreign,
        "dependency_audit": {
            "chain_producer": (
                "each cluster CTA redundantly reads global C_(b-1,b) and "
                "builds a private shared-memory reflector chain"
            ),
            "chain_consumer": (
                "owner CTA b%4 updates D_b and both stored copies of C_(b,b+1)"
            ),
            "production_missing_edge": (
                "no cluster-wide happens-before from every CTA's final chain "
                "read to the first CTA's in-place tile write"
            ),
            "safe_new_edge": (
                "uniform cluster.sync immediately after the complete chain, "
                "before prefix and block updates"
            ),
            "same_column_write_partition": (
                "W_b={D_b,C_upper_b,C_lower_b}; W_b intersect W_c is empty "
                "for b!=c"
            ),
            "next_column_edge": (
                "existing uniform column-final cluster.sync orders all tile "
                "writes before every CTA starts the next reflector chain"
            ),
            "quad_cta_edge": (
                "all 32 threads warps execute every __syncthreads; four "
                "subgroups use distinct projection/scalar shared slices"
            ),
        },
        "candidate": {
            "name": SAFE_QUAD_NAME,
            "cluster_ctas": 4,
            "threads_per_cta": 1024,
            "subgroups": 4,
            "warps_per_subgroup": 8,
            "barriers": [
                "one uniform cluster.sync after reflector chain",
                "existing uniform cluster.sync at output-column end",
                "converged CTA-wide __syncthreads inside each update wave",
            ],
            "auxiliary_streams": False,
        },
        "actual_counts": None,
        "stage_stability": None,
        "stage_timing_safe_base_vs_safe_quad": None,
        "actual_checks": None,
        "parent_timing_production_vs_safe_quad": None,
        "rotations": [],
        "gate": None,
        "decision": "RUNNING",
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    actual = matrix_for(DECLARED_SEED)
    exact = actual[exact_mask(actual)].contiguous()
    band, native = common_band(exact)
    result["actual_counts"] = {
        "exact": int(exact.shape[0]),
        "native_band": int(native.sum().item()),
        "common_band": int(band.shape[0]),
    }

    result["stage_stability"] = stability(band)
    result["stage_timing_safe_base_vs_safe_quad"] = strict_pairs(
        lambda: research_chase(band, "safe_base"),
        lambda: research_chase(band, "safe_quad"),
        STAGE_PAIRS,
        "stage_safe",
    )
    assert_hash("after_stage")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    result["actual_checks"] = parent_checks(actual)
    if result["actual_checks"]["candidate"][0]:
        result["parent_timing_production_vs_safe_quad"] = strict_pairs(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            PARENT_PAIRS,
            "parent",
        )

    for global_seed in ROTATIONS:
        declared = _combine(DECLARED_SEED, global_seed)
        data = matrix_for(declared)
        checks = parent_checks(data)
        row = {
            "global_seed": global_seed,
            "declared_seed": declared,
            "effective_seed": benchmark_input_seed(declared),
            "checks": checks,
        }
        result["rotations"].append(row)
        print(f"rotation={global_seed} checks={checks}", flush=True)
        del data
        assert_hash(f"rotation_{global_seed}")
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")

    stability_ok = all_bitwise(result["stage_stability"], "safe_base_vs_reference")
    quad_bitwise = all_bitwise(result["stage_stability"], "safe_quad_vs_reference")
    actual_ok = bool(result["actual_checks"]["candidate"][0])
    rotations_ok = bool(
        len(result["rotations"]) == len(ROTATIONS)
        and all(row["checks"]["candidate"][0] for row in result["rotations"])
    )
    parent_timing = result["parent_timing_production_vs_safe_quad"]
    parent_faster = bool(
        parent_timing is not None
        and parent_timing["paired_saving_median_ms"] > 0.0
        and parent_timing["candidate_faster_pairs"] >= 24
    )
    result["gate"] = {
        "safe_base_stable_bitwise": stability_ok,
        "safe_quad_bitwise_to_safe_base": quad_bitwise,
        "candidate_actual_checker": actual_ok,
        "candidate_four_rotations_checker": rotations_ok,
        "candidate_parent_positive_32_pair_and_at_least_24_wins": parent_faster,
        "passed": bool(
            stability_ok
            and quad_bitwise
            and actual_ok
            and rotations_ok
            and parent_faster
        ),
    }
    result["decision"] = (
        "RESEARCH_PROMOTION_CANDIDATE"
        if result["gate"]["passed"]
        else "REJECT_OR_KEEP_RESEARCH_ONLY"
    )
    assert_hash("finish")
    result["submission_sha256_after"] = source_hash()
    result["submission_modified"] = False
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
