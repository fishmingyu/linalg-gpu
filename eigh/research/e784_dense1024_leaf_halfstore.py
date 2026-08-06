"""E784 B200 n256 leaf reducer shared-storage/resource candidate.

The production B=4 reducer owns one projected n256 matrix per 1024-thread
CTA and keeps its 32,896-element lower triangle in FP32 shared memory.  At
batch 240 this is shared-memory limited to one CTA/SM and runs in a 152+88
wave schedule on GB200.  This research candidate stores only that working
triangle in FP16 while retaining FP32 V/W, dot products, outputs, solve,
adjacent repair, and WY replay.  The 75,168-byte CTA can resident-pair.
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
from reference import check_implementation
from utils import clear_l2_cache


EXPECTED_HASH = "a5d894d4c2cd5b5cffb513922d158989729628ac9febc2043d7e1bf0592819a6"
OUTPUT = ROOT / "results/e784_dense1024_leaf_halfstore.json"
SYMBOL = "e784_dense1024_reduce256_halfstore_b4"
ROTATION = 5907
PARENT_PAIRS = 24
ISOLATED_PAIRS = 15
N = 256
B = 4
TRI = N * (N + 1) // 2
PRODUCTION_SHARED_BYTES = sub._E208_REDUCE256_SHARED_BYTES
CANDIDATE_SHARED_BYTES = (
    TRI * 2 + (2 * B * N + N + 32 + 2 * B) * 4
)
ORIGINAL_LEAF = sub._e507_dense1024_leaf_eigh_skip_newton


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def watchdog(stage: str) -> None:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(
            f"submission drift at {stage}: expected {EXPECTED_HASH}, got {observed}"
        )


def candidate_source() -> str:
    source = (
        sub._E185_N176_BLOCK4_REDUCE_SOURCE
        .replace(
            "#include <cuda_runtime.h>",
            "#include <cuda_runtime.h>\n#include <cuda_fp16.h>",
            1,
        )
        .replace(
            "constexpr int N=176,TRI=N*(N+1)/2,B=4;",
            "constexpr int N=256,TRI=N*(N+1)/2,B=4;",
            1,
        )
        .replace(
            "extern \"C\" __global__ __launch_bounds__(768,1)",
            "extern \"C\" __global__ __launch_bounds__(1024,2)",
            1,
        )
        .replace(sub._E185_N176_BLOCK4_REDUCE_NAME, SYMBOL, 1)
        .replace(
            "float total=tid<24?scratch[tid]:0.f;",
            "float total=tid<32?scratch[tid]:0.f;",
            1,
        )
        .replace(
            "total=tid<24?scratch[tid]:0.f;",
            "total=tid<32?scratch[tid]:0.f;",
            1,
        )
        .replace(
            "constexpr int PAIRS=16,ROWS=48;",
            "constexpr int PAIRS=16,ROWS=64;",
            1,
        )
    )
    old_layout = (
        " extern __shared__ float sm[];\n"
        " float*a=sm,*V=a+TRI,*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;"
    )
    new_layout = (
        " extern __shared__ __align__(16) unsigned char sm[];\n"
        " __half*a=(__half*)sm;\n"
        " float*V=(float*)(a+TRI),*W=V+B*N,*xvec=W+B*N,*scratch=xvec+N;"
    )
    if source.count(old_layout) != 1:
        raise RuntimeError("reducer shared layout changed")
    source = source.replace(old_layout, new_layout, 1)
    replacements = {
        "a[row*(row+1)/2+tid]=src[row*N+tid];": (
            "a[row*(row+1)/2+tid]=__float2half_rn(src[row*N+tid]);"
        ),
        "float value=a[row*(row+1)/2+col];": (
            "float value=__half2float(a[row*(row+1)/2+col]);"
        ),
        "float dv=a[col*(col+1)/2+col];": (
            "float dv=__half2float(a[col*(col+1)/2+col]);"
        ),
        "product=fmaf(a[rr*(rr+1)/2+cc],V[p*N+gc],product);": (
            "product=fmaf(__half2float(a[rr*(rr+1)/2+cc]),"
            "V[p*N+gc],product);"
        ),
        "float value0=a[packed];": (
            "float value0=__half2float(a[packed]);"
        ),
        "float value1=paired?a[packed+1]:0.f;": (
            "float value1=paired?__half2float(a[packed+1]):0.f;"
        ),
        "a[packed]=value0;": "a[packed]=__float2half_rn(value0);",
        "if(paired)a[packed+1]=value1;": (
            "if(paired)a[packed+1]=__float2half_rn(value1);"
        ),
        "eout[mid*N+N-2]=a[(N-1)*N/2+N-2];": (
            "eout[mid*N+N-2]=__half2float(a[(N-1)*N/2+N-2]);"
        ),
        "dout[mid*N+N-2]=a[(N-2)*(N-1)/2+N-2];": (
            "dout[mid*N+N-2]=__half2float(a[(N-2)*(N-1)/2+N-2]);"
        ),
        "dout[mid*N+N-1]=a[(N-1)*N/2+N-1];": (
            "dout[mid*N+N-1]=__half2float(a[(N-1)*N/2+N-1]);"
        ),
    }
    for old, new in replacements.items():
        count = source.count(old)
        if count != 1:
            raise RuntimeError(f"candidate source anchor count {count}: {old}")
        source = source.replace(old, new, 1)
    return source


@functools.cache
def candidate_kernel():
    source = candidate_source()
    if source.count(SYMBOL) != 1:
        raise RuntimeError("candidate symbol must be unique")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, SYMBOL), SYMBOL)


@torch.no_grad()
def candidate_reduce(leaves: torch.Tensor):
    batch = leaves.shape[0]
    saved = torch.empty_like(leaves)
    diagonal = torch.empty((batch, N), device=leaves.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
    candidate_kernel().launch(
        (batch, 1, 1), (1024, 1, 1),
        (leaves, saved, diagonal, off_diagonal, timers),
        shared_mem=CANDIDATE_SHARED_BYTES,
    )
    return saved, diagonal, off_diagonal


@torch.no_grad()
def production_reduce(leaves: torch.Tensor):
    batch = leaves.shape[0]
    saved = torch.empty_like(leaves)
    diagonal = torch.empty((batch, N), device=leaves.device)
    off_diagonal = torch.empty_like(diagonal)
    timers = torch.empty((batch, 5), device=leaves.device, dtype=torch.int64)
    sub._e208_reduce256_kernel().launch(
        (batch, 1, 1), (1024, 1, 1),
        (leaves, saved, diagonal, off_diagonal, timers),
        shared_mem=PRODUCTION_SHARED_BYTES,
    )
    return saved, diagonal, off_diagonal


@torch.no_grad()
def candidate_leaf(leaves: torch.Tensor):
    saved, diagonal, off_diagonal = candidate_reduce(leaves)
    vectors = torch.empty_like(leaves)
    values = torch.empty_like(diagonal)
    workspace = torch.empty_like(leaves)
    sub._e743_dense1024_solve256_kernel().launch(
        (leaves.shape[0], 1, 1), (256, 1, 1),
        (diagonal, off_diagonal, vectors, values, workspace),
    )
    vectors = sub.repair_twisted256_adjacent(
        vectors, values, gap_threshold=1.0e-4
    )
    vectors = sub._tensor_wy_backtransform_saved_(vectors, saved)
    return values, vectors


@contextlib.contextmanager
def patched(candidate: bool):
    sub._e507_dense1024_leaf_eigh_skip_newton = (
        candidate_leaf if candidate else ORIGINAL_LEAF
    )
    try:
        yield
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_LEAF


@torch.no_grad()
def parent(data: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


@torch.no_grad()
def audited(data: torch.Tensor, candidate: bool):
    from research import e739_dense1024_steps_cqr_combo as harness
    with patched(candidate):
        return harness.audited_parent(data, "production")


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


@torch.no_grad()
def paired(production, candidate, pairs: int, label: str):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if index % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        saving = local["production"] - local["candidate"]
        savings.append(saving)
        print(
            f"{label} pair={index + 1:02d}/{pairs} "
            f"production={local['production']:.6f} "
            f"candidate={local['candidate']:.6f} saving={saving:+.6f}",
            flush=True,
        )
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0.0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def capture_leaves(data: torch.Tensor):
    captured = {}

    def wrapper(leaves):
        captured["leaves"] = leaves.detach().clone()
        return ORIGINAL_LEAF(leaves)

    sub._e507_dense1024_leaf_eigh_skip_newton = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e507_dense1024_leaf_eigh_skip_newton = ORIGINAL_LEAF
    return captured["leaves"]


def environment():
    device = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(device)
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")
    process_text = subprocess.check_output(
        [
            "nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ], text=True,
    )
    foreign = []
    for line in process_text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) >= 3 and fields[1].removeprefix("GPU-") == str(props.uuid):
            if int(fields[0]) != os.getpid():
                foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU process: {foreign}")
    return {
        "logical_device": device,
        "name": props.name,
        "uuid": str(props.uuid),
        "default_stream_verified": True,
        "foreign_processes": foreign,
        "sm_count": props.multi_processor_count,
        "shared_memory_per_sm": props.shared_memory_per_multiprocessor,
        "shared_memory_per_block_optin": props.shared_memory_per_block_optin,
    }


@torch.no_grad()
def main():
    from research import e739_dense1024_steps_cqr_combo as harness
    watchdog("startup")
    env = environment()
    candidate_kernel()
    watchdog("after_compile")
    actual = harness.matrix_for()
    rotated = harness.matrix_for(ROTATION)
    leaves = capture_leaves(actual)
    production_reduced = production_reduce(leaves)
    candidate_reduced = candidate_reduce(leaves)
    torch.cuda.synchronize()
    reduction_differences = {
        "diagonal_max_abs": float(
            (candidate_reduced[1] - production_reduced[1]).abs().max()
        ),
        "off_diagonal_max_abs": float(
            (candidate_reduced[2] - production_reduced[2]).abs().max()
        ),
        "candidate_finite": bool(
            torch.isfinite(candidate_reduced[1]).all()
            and torch.isfinite(candidate_reduced[2]).all()
        ),
    }
    reduce_timing = paired(
        lambda: production_reduce(leaves),
        lambda: candidate_reduce(leaves),
        ISOLATED_PAIRS,
        "reduce",
    )
    leaf_timing = paired(
        lambda: ORIGINAL_LEAF(leaves),
        lambda: candidate_leaf(leaves),
        ISOLATED_PAIRS,
        "leaf",
    )
    audits = {}
    correct = True
    for label, data in (("actual", actual), ("rotation5907", rotated)):
        production_audit = audited(data, False)
        candidate_audit = audited(data, True)
        production_mask = production_audit["certificate_repair_indices"]
        candidate_mask = candidate_audit["certificate_repair_indices"]
        mask_equal = production_mask == candidate_mask
        safe = bool(
            candidate_audit["strict"] and candidate_audit["finite"]
            and mask_equal
        )
        correct &= safe
        audits[label] = {
            "production": production_audit,
            "candidate": candidate_audit,
            "guard_mask_equal": mask_equal,
            "safe": safe,
        }
        print(
            f"{label} production_mask={production_mask} "
            f"candidate_mask={candidate_mask} safe={safe}", flush=True,
        )
    parent_timing = None
    if correct:
        parent_timing = paired(
            lambda: parent(actual, False),
            lambda: parent(actual, True),
            PARENT_PAIRS,
            "parent",
        )
    result = {
        "experiment": "E784 pure-dense1024 n256 FP16 shared triangle",
        "submission_sha256_before": EXPECTED_HASH,
        "submission_sha256_after": source_hash(),
        "submission_modified": False,
        "relative_to_candidate_baseline": (
            "a5d894 global CQR in-place diagonal ridge"
        ),
        "environment": env,
        "candidate": {
            "symbol": SYMBOL,
            "batch": int(leaves.shape[0]),
            "shape": list(leaves.shape),
            "production_shared_bytes": PRODUCTION_SHARED_BYTES,
            "candidate_shared_bytes": CANDIDATE_SHARED_BYTES,
            "production_shared_ctas_per_sm_upper_bound": (
                env["shared_memory_per_sm"] // PRODUCTION_SHARED_BYTES
            ),
            "candidate_shared_ctas_per_sm_upper_bound": (
                env["shared_memory_per_sm"] // CANDIDATE_SHARED_BYTES
            ),
            "thread_ctas_per_sm_upper_bound": 2,
            "fp16_storage_only_fp32_accumulation": True,
            "production_s20_solve_repair_replay_retained": True,
        },
        "fresh_launch_profile_ms": {
            "production_reduce": 1.864603,
            "production_s20_solve": 0.529056,
            "production_adjacent_repair": 0.116960,
            "production_wy_replay_aggregate": 0.217055,
        },
        "reduction_differences": reduction_differences,
        "reduce_timing": reduce_timing,
        "leaf_timing": leaf_timing,
        "audits": audits,
        "parent_timing": parent_timing,
        "gates": {
            "actual_and_rotation5907_strict_finite_guard_equal": correct,
            "parent_ran": parent_timing is not None,
            "parent_paired_saving_ge_0.5ms": bool(
                parent_timing is not None
                and parent_timing["paired_saving_median_ms"] >= 0.5
            ),
        },
    }
    if not correct:
        result["decision"] = "REJECT_GUARD_OR_CHECKER"
    elif parent_timing is None:
        result["decision"] = "REJECT_PARENT_NOT_RUN"
    elif parent_timing["paired_saving_median_ms"] >= 0.5:
        result["decision"] = "PROMOTE_PARENT_GATE"
    else:
        result["decision"] = "REJECT_PARENT_BELOW_0.5MS"
    watchdog("finish")
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "reduction_differences": reduction_differences,
        "reduce_timing": reduce_timing,
        "leaf_timing": leaf_timing,
        "audits": {
            key: {
                "safe": value["safe"],
                "guard_mask_equal": value["guard_mask_equal"],
                "production_mask": value["production"]["certificate_repair_indices"],
                "candidate_mask": value["candidate"]["certificate_repair_indices"],
            } for key, value in audits.items()
        },
        "parent_timing": parent_timing,
        "decision": result["decision"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
