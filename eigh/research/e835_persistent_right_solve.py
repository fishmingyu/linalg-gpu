"""E835 B200 persistent four-panel root right-solve experiment."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SOURCE = ROOT / "archive/e813_candidate_504cd8ce/submission.py"
EXPECTED_HASH = "504cd8ce463dc221440f521fd96da83f05715e42c236615fe0e5512248796841"
GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
OUTPUT = ROOT / "results/e835_persistent_right_solve_504cd8ce.json"
LOG = ROOT / "results/e835_persistent_right_solve_504cd8ce.log"
FULL13_GEOMEAN_MS = 9.310058671738604
FULL13_DENSE2048_MS = 26.5697


def load_submission():
    spec = importlib.util.spec_from_file_location("e835p_submission", SOURCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sub = load_submission()
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(stage: str):
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    uuid = str(props.uuid)
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if uuid != GPU_UUID or current != default:
        raise RuntimeError(f"environment mismatch uuid={uuid} stream={current}/{default}")
    text = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,gpu_uuid,used_memory",
         "--format=csv,noheader,nounits"], text=True,
    )
    foreign = []
    for line in text.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if (len(fields) >= 3 and fields[1].removeprefix("GPU-") == uuid
                and int(fields[0]) != os.getpid()):
            foreign.append(fields)
    if foreign:
        raise RuntimeError(f"foreign GPU2 process at {stage}: {foreign}")
    return {
        "stage": stage, "name": props.name, "uuid": uuid,
        "multiprocessor_count": props.multi_processor_count,
        "shared_memory_per_sm": props.shared_memory_per_multiprocessor,
        "shared_memory_per_block_optin": props.shared_memory_per_block_optin,
        "current_stream": current, "default_stream": default,
        "foreign_processes": foreign, "archive_hash": digest(SOURCE),
        "active_hash": digest(ROOT / "submission.py"),
    }


ORIGINAL_SOLVE = sub._owned_right_solve1024
KERNEL_NAME = "e835_persistent_right_trsm1024_rows32_wmma"
KERNEL_SOURCE = (
    sub._E084_TENSOR_TRSM256_SOURCE
    .replace("constexpr int N = 256;", "constexpr int N = 1024;")
    .replace("__launch_bounds__(512, 1)", "__launch_bounds__(128, 1)")
    .replace("right_trsm256_wmma_tf32x1_w4", KERNEL_NAME)
)


def persistent_kernel():
    if not hasattr(persistent_kernel, "value"):
        persistent_kernel.value = sub.CUDAKernel(
            sub._fast_nvrtc_compile(KERNEL_SOURCE, KERNEL_NAME), KERNEL_NAME
        )
    return persistent_kernel.value


@torch.no_grad()
def persistent_solve(matrix: torch.Tensor, lower: torch.Tensor):
    batch, rows, rank = matrix.shape
    if rank != 1024:
        return ORIGINAL_SOLVE(matrix, lower)
    output = torch.empty_like(matrix)
    persistent_kernel().launch(
        (batch, (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix, lower, output, batch, rows, 1024,
            0, 0, rows, 1024, 0,
        ),
        shared_mem=(1024 * 32 + 4 * 3 * 256) * 4,
    )
    return output


@contextmanager
def patched(candidate: bool):
    sub._owned_right_solve1024 = persistent_solve if candidate else ORIGINAL_SOLVE
    try:
        yield
    finally:
        sub._owned_right_solve1024 = ORIGINAL_SOLVE


def measure(function, repeats=7):
    for _ in range(2):
        output = function(); del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record(); output = function(); end.record(); end.synchronize()
        samples.append(float(begin.elapsed_time(end))); del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


def geomean_delta(saving):
    if saving <= 0:
        return 0.0
    return FULL13_GEOMEAN_MS * (
        1.0 - ((FULL13_DENSE2048_MS - saving) / FULL13_DENSE2048_MS) ** (1.0 / 13.0)
    )


def full_parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def audit_parent(data, candidate):
    original_eigh = torch.linalg.eigh
    fallback_shapes = []

    def traced(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 2048:
            fallback_shapes.append(list(matrix.shape))
        return original_eigh(matrix, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        output = full_parent(data, candidate)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original_eigh
    return output, fallback_shapes


def paired_parent(data, pairs=10):
    samples = {"production_ms": [], "candidate_ms": []}
    savings = []
    full_parent(data, False); full_parent(data, True); torch.cuda.synchronize()
    for iteration in range(pairs):
        order = (False, True) if iteration % 2 == 0 else (True, False)
        local = {}
        for candidate in order:
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); output = full_parent(data, candidate)
            end.record(); end.synchronize()
            value = float(begin.elapsed_time(end)); del output
            label = "candidate" if candidate else "production"
            samples[f"{label}_ms"].append(value); local[label] = value
        savings.append(local["production"] - local["candidate"])
    saving = statistics.median(savings)
    return {
        **samples,
        "production_median_ms": statistics.median(samples["production_ms"]),
        "candidate_median_ms": statistics.median(samples["candidate_ms"]),
        "median_paired_saving_ms": saving,
        "candidate_wins": sum(value > 0 for value in savings),
        "paired_savings_ms": savings,
        "full13_geomean_contribution_ms": geomean_delta(saving),
    }


@torch.no_grad()
def main():
    if digest(SOURCE) != EXPECTED_HASH:
        raise RuntimeError("archive hash mismatch")
    start = environment("start")
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    captured = []

    def capture(matrix, lower):
        if len(captured) < 3:
            captured.append((matrix.detach().clone(), lower.detach().clone()))
        return ORIGINAL_SOLVE(matrix, lower)

    sub._owned_right_solve1024 = capture
    try:
        production_output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._owned_right_solve1024 = ORIGINAL_SOLVE
    production_check = check_implementation(data, production_output)
    if not production_check[0] or len(captured) != 3:
        raise RuntimeError(f"capture failed checker={production_check} calls={len(captured)}")

    calls = []
    for index, (matrix, lower) in enumerate(captured):
        reference = ORIGINAL_SOLVE(matrix, lower)
        candidate = persistent_solve(matrix, lower)
        torch.cuda.synchronize()
        difference = (candidate - reference).abs()
        production_timing = measure(lambda m=matrix, l=lower: ORIGINAL_SOLVE(m, l), 5)
        candidate_timing = measure(lambda m=matrix, l=lower: persistent_solve(m, l), 5)
        calls.append({
            "index": index, "shape": list(matrix.shape),
            "production": production_timing, "candidate": candidate_timing,
            "saving_ms": production_timing["median_ms"] - candidate_timing["median_ms"],
            "max_abs_delta": float(difference.max().item()),
            "mean_abs_delta": float(difference.mean().item()),
            "finite": bool(torch.isfinite(candidate).all().item()),
        })
        del reference, candidate

    production_audit_output, production_fallbacks = audit_parent(data, False)
    candidate_output, candidate_fallbacks = audit_parent(data, True)
    candidate_check = check_implementation(data, candidate_output)
    finite = bool(torch.isfinite(candidate_output[0]).all().item())
    parent = None
    if candidate_check[0] and finite:
        parent = paired_parent(data, 10)
    projected_stage_saving = sum(row["saving_ms"] for row in calls)
    result = {
        "experiment": "E835 persistent four-panel root right-solve",
        "measurement_source": str(SOURCE.relative_to(ROOT)),
        "measurement_hash": EXPECTED_HASH,
        "environment_start": start,
        "candidate": {
            "kernel": KERNEL_NAME,
            "grid": "batch8 x 64 row tiles = 512 CTAs",
            "threads": 128,
            "shared_bytes": (1024 * 32 + 4 * 3 * 256) * 4,
            "ownership": (
                "one CTA retains a 32x1024 RHS tile through all 64 WMMA panels, "
                "replacing four 256-column TRSM launches and three baddbmm residuals"
            ),
            "arithmetic_change": (
                "inter-256-panel residual updates move from library GEMM association "
                "to the same single-TF32 WMMA association used inside each production TRSM"
            ),
        },
        "production_checker": list(production_check),
        "production_audit_checker": list(
            check_implementation(data, production_audit_output)
        ),
        "production_n2048_fallback_shapes": production_fallbacks,
        "calls": calls,
        "isolated_three_call_saving_ms": projected_stage_saving,
        "isolated_geomean_contribution_upper_ms": geomean_delta(projected_stage_saving),
        "candidate_parent_checker": list(candidate_check),
        "candidate_parent_finite": finite,
        "candidate_n2048_fallback_shapes": candidate_fallbacks,
        "fallback_signature_equal": production_fallbacks == candidate_fallbacks,
        "parent": parent,
        "gate": {
            "required_full13_geomean_contribution_ms": 0.15,
            "required_dense2048_parent_saving_ms": 5.057613359153276,
        },
        "decision": (
            "GO" if parent is not None and parent["full13_geomean_contribution_ms"] >= 0.15
            else "NO_GO_END_TO_END_GEOMEAN_GATE"
        ),
        "production_modified": False,
        "environment_finish": environment("finish"),
        "finish_hash": digest(SOURCE),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    lines = [
        f"production_checker={production_check[0]} candidate_checker={candidate_check[0]} finite={finite} "
        f"fallbacks={production_fallbacks}->{candidate_fallbacks}",
        f"isolated_three_call_saving={projected_stage_saving:.6f}ms geomean={geomean_delta(projected_stage_saving):.6f}ms",
    ]
    for row in calls:
        lines.append(
            f"call{row['index']} prod={row['production']['median_ms']:.6f} "
            f"cand={row['candidate']['median_ms']:.6f} saving={row['saving_ms']:.6f} "
            f"max_delta={row['max_abs_delta']:.6g}"
        )
    lines.append(f"parent={parent}")
    lines.append(f"decision={result['decision']}")
    LOG.write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
