"""Pipeline pooled n320 reduction into its cluster-2 solve with PDL.

All work stays on the default CUDA queue.  Reducer CTAs signal the dependent
launch at entry; the solve grid can therefore occupy otherwise-idle SMs while
the final reducer wave runs.  A per-matrix ready word and cluster barrier make
the actual data dependency explicit.
"""

from __future__ import annotations

from contextlib import contextmanager
import ctypes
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
EXPECTED = "78da4b49761c2932a627ba4a5940ad842dff1906a45e0faa5b317443f8f8eb4a"
OUTPUT = ROOT / "results/e1015b_n320_pdl_pipeline_fenced_78da4b49.json"
REDUCE_NAME = "e1015b_reduce320_pdl_ready_fenced"
SOLVE_NAME = "e1015b_solve320_pdl_ready_fenced"
ORIGINAL = sub.owned_eigh_n320


class LaunchValue(ctypes.Union):
    _fields_ = [("pad", ctypes.c_char * 64), ("pss", ctypes.c_int)]


class LaunchAttribute(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("pad", ctypes.c_char * 4),
        ("value", LaunchValue),
    ]


class LaunchConfig(ctypes.Structure):
    _fields_ = [
        ("grid_x", ctypes.c_uint),
        ("grid_y", ctypes.c_uint),
        ("grid_z", ctypes.c_uint),
        ("block_x", ctypes.c_uint),
        ("block_y", ctypes.c_uint),
        ("block_z", ctypes.c_uint),
        ("shared_mem", ctypes.c_uint),
        ("stream", ctypes.c_void_p),
        ("attributes", ctypes.POINTER(LaunchAttribute)),
        ("attribute_count", ctypes.c_uint),
    ]


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def build_kernels():
    reduce_source = sub._e147_reduce320_source().replace(
        sub._E147_REDUCE320_NAME, REDUCE_NAME
    )
    entry = (
        " int mid=blockIdx.x,tid=threadIdx.x,warp=tid>>5,lane=tid&31;"
    )
    entry_pdl = entry + '''
 if(tid==0) asm volatile("griddepcontrol.launch_dependents;":::);'''
    if reduce_source.count(entry) != 1:
        raise RuntimeError("n320 reducer entry anchor changed")
    reduce_source = reduce_source.replace(entry, entry_pdl, 1)
    tail = '''  timers[mid*5+1]=clock64();
 }
}'''
    tail_ready = '''  timers[mid*5+1]=clock64();
 }
 __threadfence();
 __syncthreads();
 if(tid==0) timers[mid*5+4]=1ULL;
}'''
    if reduce_source.count(tail) != 1:
        raise RuntimeError("n320 reducer tail anchor changed")
    reduce_source = reduce_source.replace(tail, tail_ready, 1)

    solve_source = sub._e147_solve320_source().replace(
        sub._E147_SOLVE320_NAME, SOLVE_NAME
    )
    ready_anchor = '''  const int tid = threadIdx.x;
  const int first_row = rank * HALF;'''
    ready_wait = '''  const int tid = threadIdx.x;
  if (rank == 0 && tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  cluster.sync();
  const int first_row = rank * HALF;'''
    if solve_source.count(ready_anchor) != 1:
        raise RuntimeError("n320 solve ready anchor changed")
    solve_source = solve_source.replace(ready_anchor, ready_wait, 1)
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(reduce_source, REDUCE_NAME), REDUCE_NAME),
        sub.CUDAKernel(sub._fast_nvrtc_compile(solve_source, SOLVE_NAME), SOLVE_NAME),
    )


REDUCE, SOLVE = build_kernels()


def launch_pdl(kernel, grid, block, args, shared_mem):
    kernel._ensure_dynamic_smem_opt_in(int(shared_mem))
    packed = sub._fast_pack_args(args)
    attribute = LaunchAttribute()
    attribute.id = 6
    attribute.value.pss = 1
    config = LaunchConfig(
        int(grid[0]),
        int(grid[1]),
        int(grid[2]),
        int(block[0]),
        int(block[1]),
        int(block[2]),
        int(shared_mem),
        None,
        ctypes.pointer(attribute),
        1,
    )
    driver = sub._fast_ctypes_driver()
    driver.cuLaunchKernelEx.restype = ctypes.c_int
    driver.cuLaunchKernelEx.argtypes = [
        ctypes.POINTER(LaunchConfig),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
    ]
    error = driver.cuLaunchKernelEx(
        ctypes.byref(config), kernel._func, packed, None
    )
    sub._fast_check(error, f"cuLaunchKernelEx failed for {kernel._func_name}")


@torch.no_grad()
def candidate(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 320), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off = torch.empty_like(values)
    timers = torch.zeros((batch, 5), device=matrix.device, dtype=torch.int64)
    REDUCE.launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    launch_pdl(
        SOLVE,
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off, vectors, values, timers),
        sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def patched(enabled: bool):
    sub.owned_eigh_n320 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub.owned_eigh_n320 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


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


def paired(old, new, pairs):
    for function in (old, new, new, old):
        output = function()
        del output
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {name: elapsed(function) for name, function in order}
        base.append(row["old"])
        trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = source_hash()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    captured = []

    def capture(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    sub.owned_eigh_n320 = capture
    try:
        baseline_parent = sub.custom_kernel(data)
    finally:
        sub.owned_eigh_n320 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"captured {len(captured)} n320 calls")
    matrix = captured[0]
    production_leaf = ORIGINAL(matrix)
    candidate_leaf = candidate(matrix)
    leaf_differences = {
        "q_max_abs": float((production_leaf[0] - candidate_leaf[0]).abs().amax()),
        "l_max_abs": float((production_leaf[1] - candidate_leaf[1]).abs().amax()),
        "q_bitwise": bool(torch.equal(production_leaf[0], candidate_leaf[0])),
        "l_bitwise": bool(torch.equal(production_leaf[1], candidate_leaf[1])),
    }
    del production_leaf, candidate_leaf
    stage = paired(lambda: ORIGINAL(matrix), lambda: candidate(matrix), 24)
    candidate_parent = parent(data, True)
    parent_checker = list(check_implementation(data, candidate_parent))
    parent_difference = {
        "q_max_abs": float((baseline_parent[0] - candidate_parent[0]).abs().amax()),
        "l_max_abs": float((baseline_parent[1] - candidate_parent[1]).abs().amax()),
        "q_bitwise": bool(torch.equal(baseline_parent[0], candidate_parent[0])),
        "l_bitwise": bool(torch.equal(baseline_parent[1], candidate_parent[1])),
    }
    del baseline_parent, candidate_parent
    parent_timing = (
        paired(lambda: parent(data, False), lambda: parent(data, True), 24)
        if parent_checker[0] and stage["paired_saving_median_ms"] >= 0.25
        else None
    )
    result = {
        "experiment": "E1015b fenced n320 per-matrix-ready PDL pipeline",
        "submission_sha256": digest,
        "default_queue_only": True,
        "matrix_shape": list(matrix.shape),
        "leaf_differences": leaf_differences,
        "stage_timing": stage,
        "parent_checker": parent_checker,
        "parent_difference": parent_difference,
        "parent_timing": parent_timing,
        "decision": (
            "CONTINUE_PARENT"
            if parent_timing is not None
            else "NO_GO_STAGE"
        ),
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
