"""Four-way intra-CTA B32 chase schedule for the E549 n1024 common wave."""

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


EXPECTED_HASH = "f180b4d9cded7ea2c27aaf21204d5f6c7936facf09ed08cc9d7a6562d03d20a6"
RESULT_PATH = ROOT / "results/bw476_e549_chase_quad.json"
DECLARED_SEED = 770002
ROTATIONS = (17, 5907, 99173, 20260703)
STAGE_PAIRS = 24
PARENT_PAIRS = 32
KERNEL_NAME = "bw476_e549_band32_n1024_cluster4_quad"
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_hash(stage):
    current = source_hash()
    if current != EXPECTED_HASH:
        raise RuntimeError(f"source drift at {stage}: {current}")


def candidate_source():
    source = (
        sub._e184_n512_cluster2_source()
        .replace("constexpr int n = 512;", "constexpr int n = 1024;")
        .replace("constexpr int max_blocks = 16;", "constexpr int max_blocks = 32;")
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x / 4;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, KERNEL_NAME)
    )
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
def candidate_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(candidate_source(), KERNEL_NAME),
        KERNEL_NAME,
    )


@torch.no_grad()
def candidate_chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    candidate_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextlib.contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = (
        candidate_chase if enabled else ORIGINAL_CHASE
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE


@torch.no_grad()
def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def matrix_for(declared):
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def exact_mask(data):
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
    exact = ~(dense | repeated | clustered)
    return exact


@torch.no_grad()
def common_band(exact):
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    band = exact[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense, precision="tf32", save_panels=False
    )
    return torch.cat((reduced, band), dim=0), native


def timed_once(function):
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
def strict_pairs(production, candidate, pairs, label):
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
        "independent_reduction_fraction": 1.0 - candidate_median / production_median,
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
    }


@torch.no_grad()
def parent_checks(data):
    production = parent(data, False)
    candidate = parent(data, True)
    torch.cuda.synchronize()
    result = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, candidate),
    }
    del production, candidate
    return result


def foreign_processes(uuid):
    completed = subprocess.run(
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory "
        "--format=csv,noheader,nounits",
        shell=True,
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

    actual = matrix_for(DECLARED_SEED)
    exact = actual[exact_mask(actual)].contiguous()
    band, native = common_band(exact)
    production_stage = ORIGINAL_CHASE(band)
    candidate_stage = candidate_chase(band)
    torch.cuda.synchronize()
    stage_difference = {
        "tridiagonal_max_abs": float(
            (production_stage[0] - candidate_stage[0]).abs().amax().item()
        ),
        "reflector_max_abs": float(
            (production_stage[1] - candidate_stage[1]).abs().amax().item()
        ),
        "tridiagonal_bitwise_equal": bool(
            torch.equal(production_stage[0], candidate_stage[0])
        ),
        "reflector_bitwise_equal": bool(
            torch.equal(production_stage[1], candidate_stage[1])
        ),
    }
    del production_stage, candidate_stage
    stage_timing = strict_pairs(
        lambda: ORIGINAL_CHASE(band),
        lambda: candidate_chase(band),
        STAGE_PAIRS,
        "stage",
    )
    stage_gate = bool(
        stage_timing["paired_reduction_fraction"] >= 0.10
        and stage_difference["tridiagonal_bitwise_equal"]
        and stage_difference["reflector_bitwise_equal"]
    )
    result = {
        "experiment": "BW476_e549_chase_quad",
        "submission_sha256_before": EXPECTED_HASH,
        "device": {
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_queue_verified": True,
        },
        "foreign_gpu_processes_before": foreign,
        "actual_counts": {
            "exact": int(exact.shape[0]),
            "native_band": int(native.sum().item()),
            "common_band": int(band.shape[0]),
        },
        "prior_art_audit": {
            "e436_simple_sweep": (
                "16 cluster/thread configurations exhausted; cluster4x1024 "
                "was best at ~28.05ms, cluster8x512 ~32.1ms"
            ),
            "e214_n512": (
                "two 8-warp subgroups process two independent blocks per CTA; "
                "used as the scheduling pattern, not copied as an n1024 result"
            ),
            "native_band_and_operator_replay": (
                "already integrated; this candidate does not alter routing, "
                "polar, solve, H64/operator replay, or panel transforms"
            ),
            "novel_delta": (
                "generalize intra-CTA batching to four 8-warp subgroups in the "
                "cluster4x1024 n1024 chase, processing four rank-strided blocks "
                "concurrently when all four have a right neighbor"
            ),
        },
        "candidate": {
            "kernel": KERNEL_NAME,
            "cluster": 4,
            "threads": 1024,
            "quad_subgroups": 4,
            "warps_per_subgroup": 8,
            "fallback_tail_schedule": "original all-32-warp single-block loop",
            "auxiliary_streams": False,
        },
        "stage_difference": stage_difference,
        "stage_timing": stage_timing,
        "stage_gate_ge_10_percent_and_bitwise": stage_gate,
        "actual_checks": None,
        "parent_timing": None,
        "rotations": [],
        "gate": None,
        "decision": "RUNNING",
    }
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    assert_hash("after_stage")
    if not stage_gate:
        result["decision"] = "REJECT_STAGE_GATE"
        result["submission_sha256_after"] = source_hash()
        result["submission_modified"] = False
        RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        return

    result["actual_checks"] = parent_checks(actual)
    if all(check[0] for check in result["actual_checks"].values()):
        result["parent_timing"] = strict_pairs(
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

    all_checks = bool(
        result["actual_checks"] is not None
        and all(check[0] for check in result["actual_checks"].values())
        and len(result["rotations"]) == 4
        and all(
            all(check[0] for check in row["checks"].values())
            for row in result["rotations"]
        )
    )
    parent_gate = bool(
        result["parent_timing"] is not None
        and result["parent_timing"]["paired_reduction_fraction"] >= 0.005
    )
    result["gate"] = {
        "stage_ge_10_percent": stage_gate,
        "parent_ge_half_percent_32_pairs": parent_gate,
        "actual_and_four_rotations": all_checks,
        "passed": stage_gate and parent_gate and all_checks,
    }
    result["decision"] = (
        "PROMOTE_ROUTE_LOCAL_CHASE_QUAD"
        if result["gate"]["passed"]
        else "REJECT_PARENT_OR_CORRECTNESS_GATE"
    )
    assert_hash("finish")
    result["submission_sha256_after"] = source_hash()
    result["submission_modified"] = False
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "stage_difference": stage_difference,
                "stage_timing": stage_timing,
                "parent_timing": result["parent_timing"],
                "gate": result["gate"],
                "decision": result["decision"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
