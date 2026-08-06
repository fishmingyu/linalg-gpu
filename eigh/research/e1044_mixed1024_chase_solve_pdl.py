"""E1044: default-queue PDL from mixed1024 B32 chase into tri solve.

The cluster-4 chase publishes one ready word per completed matrix.  Four
dependent solve CTAs wait only for their own matrix.  This is a bitwise dataflow
change: the numerical kernels and their instruction order are unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "dc1bf854b36d25846d25ea00afeaccc3112d80cf352463f05edd67e026ac1442"
OUTPUT = ROOT / "results/e1044_mixed1024_chase_solve_pdl_dc1bf854.json"
CHASE_NAME = "e1044_band32_n1024_cluster4_pdl_ready"
SOLVE_NAME = "e1044_tridiag1024_pdl_wait"
ORIGINAL_CHASE = sub._e549_band32_to_tridiagonal_n1024
ORIGINAL_SOLVE = sub._e549_tridiag_solve1024
_READY = None


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def capture_source(builder, target_name):
    captured = []
    compile_original = sub._fast_nvrtc_compile

    def capture(source, name, *args, **kwargs):
        if name == target_name:
            captured.append(source)
        return compile_original(source, name, *args, **kwargs)

    sub._fast_nvrtc_compile = capture
    try:
        builder.cache_clear()
        builder()
    finally:
        sub._fast_nvrtc_compile = compile_original
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} sources for {target_name}")
    return captured[0]


def build_kernels():
    chase = capture_source(
        sub._e549_band32_n1024_cluster4_kernel,
        sub._E549_BAND32_N1024_CLUSTER4_NAME,
    ).replace(sub._E549_BAND32_N1024_CLUSTER4_NAME, CHASE_NAME, 1)
    chase_signature = """    float* __restrict__ matrices,
    float* __restrict__ reflectors
) {"""
    chase_signature_ready = """    float* __restrict__ matrices,
    float* __restrict__ reflectors,
    unsigned long long* __restrict__ ready
) {"""
    if chase.count(chase_signature) != 1:
        raise RuntimeError("chase signature changed")
    chase = chase.replace(chase_signature, chase_signature_ready, 1)
    chase_entry = """    const int tid = threadIdx.x;
    const int lane = tid & 31;"""
    chase_entry_pdl = """    const int tid = threadIdx.x;
    if (tid == 0)
        asm volatile("griddepcontrol.launch_dependents;" :::);
    const int lane = tid & 31;"""
    if chase.count(chase_entry) != 1:
        raise RuntimeError("chase entry changed")
    chase = chase.replace(chase_entry, chase_entry_pdl, 1)
    chase_tail = """        cluster.sync();
    }
}
"""
    chase_tail_ready = """        cluster.sync();
    }
    __threadfence();
    cluster.sync();
    if (rank == 0 && tid == 0)
        ready[batch] = 1ULL;
}
"""
    if chase.count(chase_tail) != 1:
        raise RuntimeError("chase tail changed")
    chase = chase.replace(chase_tail, chase_tail_ready, 1)

    solve = capture_source(
        sub._e549_tridiag1024_kernel, sub._E549_TRIDIAG1024_NAME
    ).replace(sub._E549_TRIDIAG1024_NAME, SOLVE_NAME, 1)
    solve_signature = """    float* __restrict__ values,
    float* __restrict__ left_workspace) {"""
    solve_signature_ready = """    float* __restrict__ values,
    float* __restrict__ left_workspace,
    const volatile unsigned long long* __restrict__ ready) {"""
    if solve.count(solve_signature) != 1:
        raise RuntimeError("solve signature changed")
    solve = solve.replace(solve_signature, solve_signature_ready, 1)
    solve_anchor = """    const long long mb = (long long)batch * N * N;
    __shared__ float diagonal[N];"""
    solve_wait = """    const long long mb = (long long)batch * N * N;
    if (threadIdx.x == 0) {
        while (ready[batch] == 0ULL) __nanosleep(64);
    }
    __syncthreads();
    __shared__ float diagonal[N];"""
    if solve.count(solve_anchor) != 1:
        raise RuntimeError("solve wait anchor changed")
    solve = solve.replace(solve_anchor, solve_wait, 1)
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(chase, CHASE_NAME), CHASE_NAME),
        sub.CUDAKernel(sub._fast_nvrtc_compile(solve, SOLVE_NAME), SOLVE_NAME),
    )


CHASE, SOLVE = build_kernels()


@torch.no_grad()
def candidate_chase(matrix):
    global _READY
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    _READY = torch.zeros(matrix.shape[0], device=matrix.device, dtype=torch.int64)
    CHASE.launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors, _READY),
    )
    return output, reflectors


@torch.no_grad()
def candidate_solve(matrix):
    global _READY
    if _READY is None:
        raise RuntimeError("candidate solve without chase")
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 1024), device=matrix.device)
    workspace = torch.empty_like(matrix)
    SOLVE.launch_pdl(
        (batch * 4, 1, 1),
        (256, 1, 1),
        (matrix, vectors, values, workspace, _READY),
    )
    return vectors, values


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = (
        candidate_chase if enabled else ORIGINAL_CHASE
    )
    sub._e549_tridiag_solve1024 = candidate_solve if enabled else ORIGINAL_SOLVE
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE
        sub._e549_tridiag_solve1024 = ORIGINAL_SOLVE


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(base, candidate, pairs=20):
    for function in (base, candidate, candidate, base):
        output = function(); del output
    rows = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = order[::-1]
        rows.append({name: elapsed(function) for name, function in order})
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "savings_ms": savings,
    }


@torch.no_grad()
def main():
    if source_hash() != EXPECTED:
        raise RuntimeError(f"source drift: {source_hash()}")
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    captured = []

    def capture_band(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL_CHASE(matrix)

    sub._e549_band32_to_tridiagonal_n1024 = capture_band
    try:
        baseline = sub.custom_kernel(data)
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL_CHASE
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} B32 waves")
    band = captured[0]

    def base_stage():
        tri, reflectors = ORIGINAL_CHASE(band)
        vectors, values = ORIGINAL_SOLVE(tri)
        return vectors, values, reflectors

    def candidate_stage():
        tri, reflectors = candidate_chase(band)
        vectors, values = candidate_solve(tri)
        return vectors, values, reflectors

    base_output = base_stage()
    trial_output = candidate_stage()
    equality = {
        "q_bitwise": bool(torch.equal(base_output[0], trial_output[0])),
        "l_bitwise": bool(torch.equal(base_output[1], trial_output[1])),
        "reflectors_bitwise": bool(torch.equal(base_output[2], trial_output[2])),
    }
    del base_output, trial_output
    stage = paired(base_stage, candidate_stage, 8)

    def parent(enabled):
        with patched(enabled):
            return sub.custom_kernel(data)

    trial_parent = parent(True)
    checker = list(check_implementation(data, trial_parent))
    parent_difference = {
        "q_bitwise": bool(torch.equal(baseline[0], trial_parent[0])),
        "l_bitwise": bool(torch.equal(baseline[1], trial_parent[1])),
    }
    parent_timing = (
        paired(lambda: parent(False), lambda: parent(True), 8)
        if checker[0] and stage["paired_saving_median_ms"] >= 0.10
        else None
    )
    result = {
        "experiment": "E1044 mixed1024 chase-to-solve per-matrix PDL",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "band_shape": list(band.shape),
        "equality": equality,
        "stage": stage,
        "checker": checker,
        "parent_difference": parent_difference,
        "parent": parent_timing,
        "decision": "CONTINUE_PARENT" if parent_timing else "NO_GO_STAGE",
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
