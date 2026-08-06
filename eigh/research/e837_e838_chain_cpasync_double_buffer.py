"""E837: add a two-buffer reflector-chain cp.async pipeline to E838.

The complete reflector chain precedes every in-place tile update.  Matrix
tiles for chain block b+1 are therefore immutable while block b is reduced.
Each warp stages and later consumes one 32-float row, so a warp-scoped async
wait is sufficient and the production CTA/cluster barrier DAG is unchanged.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile

import torch

from eval import _combine
from reference import check_implementation, generate_input
from research import b200_band32_safe_quad as quad
from research.benchmark_inputs import benchmark_input_seed
from research import e839_e549_two_group_pipeline as e839
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
LINEAGE_HASH = "0fa22f38285f7156317ce239fe4ff3373d90f435272f1116516ec251b716cd98"
ARCHIVE = ROOT / "archive/e836_candidate_0fa22f38/freeze.tar.gz"
ARCHIVE_SOURCE = Path("/tmp/e838_0fa22f38/submission.py")
INTEGRATED_E838_HASH = "9fd41c30c0a2c75bd62fc904ea717cda1e7c66b9312c5c47f352d99def51e79f"
INTEGRATED_E839_HASH = "c7986aee614ea1a89837cf3285795688e00937ab3c0936290ed8aed9ea7099ef"
OUTPUT = ROOT / "results/e837_e838_chain_cpasync_double_buffer.json"
NAME = "e837_e838_chain_cpasync_double_buffer"
BASE_NAME = e839.NAME
GPU_UUID = "d48750bd-4fd9-e0cc-f722-20f4efab25bf"


def load_submission():
    with tarfile.open(ARCHIVE, "r:gz") as bundle:
        member = bundle.extractfile("submission.py")
        if member is None:
            raise RuntimeError("submission.py missing from E836 archive")
        source = member.read()
    observed = hashlib.sha256(source).hexdigest()
    if observed != LINEAGE_HASH:
        raise RuntimeError(f"archive source drift: {observed}")
    if not ARCHIVE_SOURCE.is_file() or ARCHIVE_SOURCE.read_bytes() != source:
        raise RuntimeError(
            "expected the source-locked /tmp extraction prepared from the E836 archive"
        )
    spec = importlib.util.spec_from_file_location(
        "e837_archive_submission", ARCHIVE_SOURCE
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {ARCHIVE_SOURCE}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


sub = load_submission()
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def base_source() -> str:
    # The transform helpers are pure source rewrites except for this single
    # frozen-source hook.  Restore the process-global helper immediately.
    active = quad.sub
    try:
        quad.sub = sub
        return e839.candidate_source()
    finally:
        quad.sub = active


def once(source: str, old: str, new: str) -> str:
    if source.count(old) != 1:
        raise RuntimeError(f"anchor count {source.count(old)}: {old[:96]!r}")
    return source.replace(old, new, 1)


def candidate_source() -> str:
    source = base_source().replace(BASE_NAME, NAME)
    source = once(
        source,
        "    __shared__ float scalar[4];\n",
        "    __shared__ float scalar[4];\n"
        "    __shared__ float chain_tile[2][32][32];\n",
    )
    old = r'''        // The first column of H_k is all that is needed to create the next
        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.
        for (int block = 1; block < block_count; ++block) {
            const int previous_start = first_support + (block - 1) * bandwidth;
            const int support_start = previous_start + bandwidth;
            const int length = min(bandwidth, n - support_start);
            for (int row = warp; row < length; row += warps) {
                float dot = 0.0f;
                for (int j = lane; j < bandwidth; j += 32) {
                    const float h_column = (j == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j]
                            * vectors[block - 1][0];
                    dot += matrices[matrix_base
                        + (long long)(support_start + row) * n
                        + previous_start + j] * h_column;
                }
                dot = warp_sum(dot);
                if (lane == 0) vectors[block][row] = dot;
            }
            __syncthreads();
            if (warp == 0) {
                const int i0 = lane;
                const int i1 = lane + 32;
                float x0 = i0 < length ? vectors[block][i0] : 0.0f;
                float x1 = i1 < length ? vectors[block][i1] : 0.0f;
                float norm2 = warp_sum(x0 * x0 + x1 * x1);
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                norm2 = warp_sum(x0 * x0 + x1 * x1);
                float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                    ? rsqrtf(norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
                x0 *= inverse_norm;
                x1 *= inverse_norm;
                vectors[block][i0] = x0;
                vectors[block][i1] = x1;
                const long long destination = reflector_base
                    + ((long long)output_column * max_blocks + block)
                        * storage_band;
                reflectors[destination + i0] = x0;
                reflectors[destination + i1] = x1;
            }
            __syncthreads();
        }
'''
    new = r'''        // The first column of H_k is all that is needed to create the next
        // bulge: x_{k+1} = A[S_{k+1},S_k] H_k e_0.  Stage block 1, then
        // overlap every following tile with the current reflector reduction.
        if (block_count > 1) {
            const int support_start = first_support + bandwidth;
            const int length = min(bandwidth, n - support_start);
            if (warp < length && lane < bandwidth) {
                const int dst = __cvta_generic_to_shared(
                    &chain_tile[1][warp][lane]);
                const float* src = matrices + matrix_base
                    + (long long)(support_start + warp) * n
                    + first_support + lane;
                asm volatile(
                    "cp.async.ca.shared.global [%0], [%1], 4;"
                    :: "r"(dst), "l"(src));
            }
            asm volatile("cp.async.commit_group;");
        }
        for (int block = 1; block < block_count; ++block) {
            const int previous_start = first_support + (block - 1) * bandwidth;
            const int support_start = previous_start + bandwidth;
            const int length = min(bandwidth, n - support_start);
            if (block + 1 < block_count) {
                const int next_previous = first_support + block * bandwidth;
                const int next_support = next_previous + bandwidth;
                const int next_length = min(bandwidth, n - next_support);
                if (warp < next_length && lane < bandwidth) {
                    const int dst = __cvta_generic_to_shared(
                        &chain_tile[(block + 1) & 1][warp][lane]);
                    const float* src = matrices + matrix_base
                        + (long long)(next_support + warp) * n
                        + next_previous + lane;
                    asm volatile(
                        "cp.async.ca.shared.global [%0], [%1], 4;"
                        :: "r"(dst), "l"(src));
                }
                asm volatile("cp.async.commit_group;");
                asm volatile("cp.async.wait_group 1;" ::: "memory");
            } else {
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            }
            __syncwarp();
            for (int row = warp; row < length; row += warps) {
                float dot = 0.0f;
                for (int j = lane; j < bandwidth; j += 32) {
                    const float h_column = (j == 0 ? 1.0f : 0.0f)
                        - 2.0f * vectors[block - 1][j]
                            * vectors[block - 1][0];
                    dot += chain_tile[block & 1][row][j] * h_column;
                }
                dot = warp_sum(dot);
                if (lane == 0) vectors[block][row] = dot;
            }
            __syncthreads();
            if (warp == 0) {
                const int i0 = lane;
                const int i1 = lane + 32;
                float x0 = i0 < length ? vectors[block][i0] : 0.0f;
                float x1 = i1 < length ? vectors[block][i1] : 0.0f;
                float norm2 = warp_sum(x0 * x0 + x1 * x1);
                float alpha = lane == 0
                    ? (x0 >= 0.0f ? -sqrtf(norm2) : sqrtf(norm2)) : 0.0f;
                alpha = __shfl_sync(0xffffffffu, alpha, 0);
                if (lane == 0) x0 -= alpha;
                norm2 = warp_sum(x0 * x0 + x1 * x1);
                float inverse_norm = lane == 0 && norm2 > 1.0e-40f
                    ? rsqrtf(norm2) : 0.0f;
                inverse_norm = __shfl_sync(0xffffffffu, inverse_norm, 0);
                x0 *= inverse_norm;
                x1 *= inverse_norm;
                vectors[block][i0] = x0;
                vectors[block][i1] = x1;
                const long long destination = reflector_base
                    + ((long long)output_column * max_blocks + block)
                        * storage_band;
                reflectors[destination + i0] = x0;
                reflectors[destination + i1] = x1;
            }
            __syncthreads();
        }
'''
    return once(source, old, new)


_BASE_KERNEL = None
_KERNEL = None


def base_kernel():
    global _BASE_KERNEL
    if _BASE_KERNEL is None:
        _BASE_KERNEL = sub.CUDAKernel(
            sub._fast_nvrtc_compile(base_source(), BASE_NAME), BASE_NAME
        )
    return _BASE_KERNEL


def kernel():
    global _KERNEL
    if _KERNEL is None:
        _KERNEL = sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)
    return _KERNEL


@torch.no_grad()
def launch_chase(matrix, selected_kernel):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    selected_kernel.launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


def base_chase(matrix):
    return launch_chase(matrix, base_kernel())


def chase(matrix):
    return launch_chase(matrix, kernel())


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e549_band32_to_tridiagonal_n1024 = chase if candidate else base_chase
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def exact_mask(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def common_band(matrix):
    exact = matrix[exact_mask(matrix)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    native_input = exact[native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense, precision="tf32", save_panels=False
    )
    return torch.cat((reduced, native_input), dim=0)


def equality(baseline, candidate):
    # The replay builder reads only the first 32 lanes of each mathematically
    # active reflector.  The remaining torch.empty workspace is intentionally
    # unwritten by both kernels and must not be compared as output data.
    mask = torch.zeros((1024, 32, 64), device=baseline[1].device, dtype=torch.bool)
    for column in range(1022):
        count = (1024 - column - 2 + 31) // 32
        mask[column, :count, :32] = True
    base_ref = baseline[1][:, mask]
    candidate_ref = candidate[1][:, mask]
    return {
        "tri": bool(torch.equal(baseline[0], candidate[0])),
        "ref": bool(torch.equal(base_ref, candidate_ref)),
        "ref_full_workspace": bool(torch.equal(baseline[1], candidate[1])),
        "max_tri": float((baseline[0] - candidate[0]).abs().amax()),
        "max_ref": float((base_ref - candidate_ref).abs().amax()),
    }


def elapsed(function):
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


def paired(production, candidate, pairs):
    for function in (production, candidate) * 6:
        output = function()
        del output
    torch.cuda.synchronize()
    aa, bb, savings = [], [], []
    for index in range(pairs):
        values = [
            elapsed(production),
            elapsed(candidate),
            elapsed(candidate),
            elapsed(production),
        ]
        old = 0.5 * (values[0] + values[3])
        new = 0.5 * (values[1] + values[2])
        aa.append(old)
        bb.append(new)
        savings.append(old - new)
        print(index, values, savings[-1], flush=True)
    return {
        "old_median_ms": statistics.median(aa),
        "new_median_ms": statistics.median(bb),
        "paired_saving_median_ms": statistics.median(savings),
        "new_wins": sum(value > 0 for value in savings),
        "paired_savings_ms": savings,
    }


def environment():
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    uuid = str(properties.uuid).removeprefix("GPU-")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if uuid != GPU_UUID:
        raise RuntimeError(f"expected physical GPU3, got {uuid}")
    if current != default:
        raise RuntimeError("not running on the CUDA default stream")
    process_text = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    foreign = []
    for line in process_text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (
            len(fields) >= 3
            and fields[1].removeprefix("GPU-") == uuid
            and int(fields[0]) != os.getpid()
        ):
            foreign.append({"pid": int(fields[0]), "used_memory_mib": fields[2]})
    if foreign:
        raise RuntimeError(f"foreign GPU3 process: {foreign}")
    return {
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "logical_device": device,
        "name": properties.name,
        "uuid": uuid,
        "default_stream": True,
        "foreign_processes": foreign,
    }


@torch.no_grad()
def main() -> None:
    active_hash_start = source_hash()
    env = environment()
    matrix = matrix_for()
    band = common_band(matrix)
    old = base_chase(band)
    new = chase(band)
    equality_result = equality(old, new)
    stage = paired(lambda: base_chase(band), lambda: chase(band), 20)
    stage_gate = (
        equality_result["tri"]
        and equality_result["ref"]
        and stage["paired_saving_median_ms"] >= 0.8
    )
    checker = list(check_implementation(matrix, parent(matrix, True))) if stage_gate else None
    parent_timing = (
        paired(lambda: parent(matrix, False), lambda: parent(matrix, True), 12)
        if checker and checker[0]
        else None
    )
    result = {
        "experiment": "E837 additive chain cp.async double buffer over E839",
        "lineage_submission_sha256": LINEAGE_HASH,
        "archive": str(ARCHIVE.relative_to(ROOT)),
        "active_submission_sha256_at_start_ignored": active_hash_start,
        "integrated_e838_sha256": INTEGRATED_E838_HASH,
        "integrated_e839_sha256": INTEGRATED_E839_HASH,
        "comparison_base": "archive-derived E839 two-group pipeline",
        "device": env,
        "static_bound": {
            "e838_ncu_ms": 24.105248,
            "global_load_bytes": 16905403104,
            "cp_async_subset_bytes": 7258048352,
            "conventional_global_load_upper_bytes": 9647354752,
            "algorithmic_redundant_chain_bytes": 7801167360,
            "chain_buffers_bytes_per_cta": 8192,
            "new_cta_or_cluster_barriers": 0,
            "dependency": "tile b+1 is immutable until the full chain ends",
        },
        "equality": equality_result,
        "stage": stage,
        "stage_gate_ge_0p8_ms": stage_gate,
        "checker": checker,
        "parent": parent_timing,
        "parent_gate_positive": bool(
            parent_timing and parent_timing["paired_saving_median_ms"] > 0.0
        ),
        "active_submission_sha256_at_finish_ignored": source_hash(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
