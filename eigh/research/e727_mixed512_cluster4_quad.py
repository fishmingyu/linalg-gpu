"""E727 corrected cluster4/dual-subgroup mixed512 B32 chase audit.

The abandoned E724 harness paired a final block with a non-final block.  The
two warp subgroups then took different branches around CTA-wide barriers and
deadlocked.  E727 pairs only when the second block is also non-final; a final
block is processed by the next unpaired wave.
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
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "20eae6dc0b3a4f7dfa43f66df2dbc112d071524a7b1d47c3219674a150af7582"
RESULT_PATH = ROOT / "results/e727_mixed512_cluster4_quad.json"
NAME = "e727_band32_n512_cluster4_dual_safe_final"
ORIGINAL = sub._e214_band32_to_tridiagonal_n512
ROTATIONS = (None, 17, 5907, 99173, 20260703)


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
        fields = [field.strip() for field in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1] == uuid
            and int(fields[0]) != os.getpid()
        ):
            rows.append(fields)
    return rows


def candidate_source() -> str:
    source = (
        sub._e184_n512_cluster2_source()
        .replace("__cluster_dims__(2, 1, 1)", "__cluster_dims__(4, 1, 1)")
        .replace("const int batch = blockIdx.x >> 1;", "const int batch = blockIdx.x >> 2;")
        .replace("block += 2", "block += 4")
        .replace(sub._E184_N512_CLUSTER2_NAME, NAME)
    )
    source = source.replace(
        "__shared__ float left_projection[storage_band];",
        "__shared__ float left_projection[2][storage_band];",
    ).replace(
        "__shared__ float right_projection[storage_band];",
        "__shared__ float right_projection[2][storage_band];",
    ).replace(
        "__shared__ float scalar;", "__shared__ float scalar[2];",
    )
    header = "        for (int block = rank; block < block_count; block += 4) {"
    if source.count(header) != 1:
        raise RuntimeError("owned-block anchor changed")
    start = source.index(header)
    end = source.rindex("        cluster.sync();")
    segment = source[start:end]
    segment = segment.replace(
        header,
        "        for (int block_wave = rank; block_wave < block_count; "
        "block_wave += (block_wave + 5 < block_count ? 8 : 4)) {\n"
        "            // Pair only when subgroup 1 is not the final block.\n"
        "            // Otherwise subgroup 1 would continue while subgroup 0\n"
        "            // enters CTA-wide barriers in the cross-tile branch.\n"
        "            const bool paired = block_wave + 5 < block_count;\n"
        "            const int subgroup = paired ? (warp >> 3) : 0;\n"
        "            const int local_warp = paired ? (warp & 7) : warp;\n"
        "            const int local_warps = paired ? 8 : warps;\n"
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


def static_audit(source: str) -> dict:
    ownership = {}
    for block_count in range(1, 17):
        owners = []
        waves = []
        for rank in range(4):
            block_wave = rank
            while block_wave < block_count:
                paired = block_wave + 5 < block_count
                blocks = [block_wave]
                if paired:
                    blocks.append(block_wave + 4)
                # In a paired wave both subgroups must take the non-final path.
                if paired and any(block + 1 >= block_count for block in blocks):
                    raise RuntimeError(
                        f"divergent final branch: count={block_count} "
                        f"rank={rank} blocks={blocks}"
                    )
                owners.extend(blocks)
                waves.append(
                    {"rank": rank, "blocks": blocks, "paired": paired}
                )
                block_wave += 8 if paired else 4
        if sorted(owners) != list(range(block_count)):
            raise RuntimeError(
                f"ownership gap/duplicate: count={block_count} owners={owners}"
            )
        ownership[str(block_count)] = waves

    checks = {
        "cluster4": source.count("__cluster_dims__(4, 1, 1)") == 1,
        "batch_div4": source.count("const int batch = blockIdx.x >> 2;") == 1,
        "two_shared_projection_banks": (
            source.count("left_projection[2][storage_band]") == 1
            and source.count("right_projection[2][storage_band]") == 1
            and source.count("scalar[2]") == 1
        ),
        "subgroup_indexed_projection_access": (
            "right_projection[subgroup][" in source
            and "left_projection[subgroup][" in source
            and "scalar[subgroup]" in source
        ),
        "safe_pair_condition": source.count("block_wave + 5 < block_count") == 2,
        "cta_barriers_unchanged": source.count("__syncthreads();") == 11,
        "one_column_final_cluster_barrier": source.count("cluster.sync();") == 1,
        "all_block_counts_owned_once": True,
        "no_paired_final_branch": True,
    }
    return {
        "checks": checks,
        "all_checks": all(checks.values()),
        "ownership": ownership,
        "original_e724_deadlock": {
            "block_count": 16,
            "rank": 3,
            "blocks": [11, 15],
            "cause": (
                "subgroup1 block15 executes final-block continue while "
                "subgroup0 block11 reaches CTA-wide cross-tile barriers"
            ),
        },
    }


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def candidate(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextlib.contextmanager
def patched(use_candidate: bool):
    sub._e214_band32_to_tridiagonal_n512 = candidate if use_candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL


def matrix_for(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def common_band(data: torch.Tensor):
    masks = sub.mixed_profile_masks(data)
    return data[masks["band"]].contiguous()


@torch.no_grad()
def parent(data: torch.Tensor, use_candidate: bool):
    with patched(use_candidate):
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


@torch.no_grad()
def paired(old, new, pairs: int, label: str):
    old(); new(); new(); old(); torch.cuda.synchronize()
    production, candidate_samples, savings = [], [], []
    for index in range(pairs):
        order = ((False, old), (True, new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for candidate_label, function in order:
            row[candidate_label] = elapsed(function)
        production.append(row[False])
        candidate_samples.append(row[True])
        savings.append(row[False] - row[True])
        print(
            f"{label} pair={index + 1:02d}/{pairs} "
            f"prod={row[False]:.6f} cand={row[True]:.6f} "
            f"saving={savings[-1]:+.6f}",
            flush=True,
        )
    return {
        "production_median_ms": statistics.median(production),
        "candidate_median_ms": statistics.median(candidate_samples),
        "saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_samples_ms": production,
        "candidate_samples_ms": candidate_samples,
        "paired_savings_ms": savings,
    }


def write_progress(result: dict, phase: str) -> None:
    result["phase"] = phase
    result["submission_sha256_at_progress"] = source_hash()
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


@torch.no_grad()
def main() -> None:
    assert_hash("start")
    source = candidate_source()
    audit = static_audit(source)
    result = {
        "experiment": "E727 mixed512 cluster4 dual-subgroup safe-final",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_modified": False,
        "static_audit": audit,
    }
    write_progress(result, "static_complete")
    print("static", json.dumps(audit["checks"], sort_keys=True), flush=True)
    if not audit["all_checks"]:
        result["decision"] = "HARD_NO_GO_STATIC_AUDIT"
        write_progress(result, "finished")
        return

    device = torch.cuda.current_device()
    current_stream = int(torch.cuda.current_stream(device).cuda_stream)
    default_stream = int(torch.cuda.default_stream(device).cuda_stream)
    props = torch.cuda.get_device_properties(device)
    foreign = foreign_processes(str(props.uuid))
    if current_stream != default_stream:
        raise RuntimeError("default CUDA stream required")
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")
    result["environment"] = {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_index": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "current_stream": current_stream,
        "default_stream": default_stream,
        "foreign_processes": foreign,
    }

    compile_begin = time.perf_counter()
    compiled = kernel()
    del compiled
    result["compile_seconds"] = time.perf_counter() - compile_begin
    write_progress(result, "compile_complete")
    print(f"compile_seconds={result['compile_seconds']:.3f}", flush=True)

    data = matrix_for()
    band = common_band(data)
    result["band_count"] = int(band.shape[0])

    smoke_begin = time.perf_counter()
    smoke_production = ORIGINAL(band[:1])
    smoke_candidate = candidate(band[:1])
    torch.cuda.synchronize()
    result["smoke"] = {
        "wall_seconds": time.perf_counter() - smoke_begin,
        "matrix_max_abs": float(
            (smoke_candidate[0] - smoke_production[0]).abs().amax().item()
        ),
        "reflector_max_abs": float(
            (smoke_candidate[1] - smoke_production[1]).abs().amax().item()
        ),
        "finite": bool(
            torch.isfinite(smoke_candidate[0]).all().item()
            and torch.isfinite(smoke_candidate[1]).all().item()
        ),
    }
    del smoke_production, smoke_candidate
    write_progress(result, "smoke_complete")
    print("smoke", result["smoke"], flush=True)

    production = ORIGINAL(band)
    stability = []
    for trial in range(4):
        trial_output = candidate(band)
        torch.cuda.synchronize()
        stability.append(
            {
                "trial": trial,
                "matrix_max_abs": float(
                    (trial_output[0] - production[0]).abs().amax().item()
                ),
                "reflector_max_abs": float(
                    (trial_output[1] - production[1]).abs().amax().item()
                ),
                "finite": bool(
                    torch.isfinite(trial_output[0]).all().item()
                    and torch.isfinite(trial_output[1]).all().item()
                ),
            }
        )
        del trial_output
    del production
    result["stability"] = stability
    result["stage24"] = paired(
        lambda: ORIGINAL(band), lambda: candidate(band), 24, "stage"
    )
    stage = result["stage24"]
    stage_gate = (
        all(row["finite"] for row in stability)
        and stage["saving_median_ms"] >= 0.25
        and stage["wins"] >= 18
    )
    result["stage_gate"] = {
        "finite": all(row["finite"] for row in stability),
        "saving_at_least_0_25_ms": stage["saving_median_ms"] >= 0.25,
        "wins_at_least_18_of_24": stage["wins"] >= 18,
        "passed": stage_gate,
    }
    write_progress(result, "stage_complete")

    if stage_gate:
        checks = []
        strict = True
        for rotation in ROTATIONS:
            local = data if rotation is None else matrix_for(rotation)
            output = parent(local, True)
            check = check_implementation(local, output)
            finite = all(torch.isfinite(item).all().item() for item in output)
            row = {
                "rotation": rotation,
                "checker": list(check),
                "finite": finite,
            }
            checks.append(row)
            strict &= bool(check[0]) and finite
            print("check", row, flush=True)
            if rotation is not None:
                del local
            if not strict:
                break
        result["checks"] = checks
        if strict:
            result["parent24"] = paired(
                lambda: parent(data, False),
                lambda: parent(data, True),
                24,
                "parent",
            )
    result["decision"] = (
        "STAGE_GO" if stage_gate else "NO_GO_BELOW_0P25MS_STAGE_GATE"
    )
    result["submission_sha256_after"] = source_hash()
    assert_hash("finish")
    write_progress(result, "finished")
    print(
        json.dumps(
            {
                "decision": result["decision"],
                "compile_seconds": result["compile_seconds"],
                "smoke": result["smoke"],
                "stage24": result["stage24"],
                "stage_gate": result["stage_gate"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
