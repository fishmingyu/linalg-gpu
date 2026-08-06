"""E1281: interleave two independent n1024 B32 chains in one CTA.

E1280 showed that a 16-warp owner is only slightly slower than the 32-warp
production CTA.  This prototype keeps 32 physical warps, assigns 16 to each
of two matrices, and gives the two workers disjoint named barriers/shared
storage.  The cluster-wide barriers remain legal because both workers execute
the same structural schedule.  An odd final matrix uses the production CTA.
"""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "41dc2d4d799b4f5ff11734e79ec6ca8c42f391cddedc4b0c1446a4cb53fe2758"
OUTPUT = ROOT / "results/e1281_mixed1024_dual_matrix_cta.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
CAPTURE = None


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def dual_source():
    name = "e1281_b32_lower_main_dual_matrix"
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, name, 1
    )

    # Preserve E1280's 16-warp arithmetic ownership for each logical worker.
    old_ownership = """const int subgroup =
                quad ? (warp >> 3) : (pair ? (warp >> 4) : 0);
            const int local_warp =
                quad ? (warp & 7) : (pair ? (warp & 15) : warp);
            const int local_warps = quad ? 8 : (pair ? 16 : warps);"""
    new_ownership = """const int subgroup =
                quad ? (warp >> 2) : (pair ? (warp >> 3) : 0);
            const int local_warp =
                quad ? (warp & 3) : (pair ? (warp & 7) : warp);
            const int local_warps = quad ? 4 : (pair ? 8 : warps);"""
    if source.count(old_ownership) != 1:
        raise RuntimeError("ownership anchor changed")
    source = source.replace(old_ownership, new_ownership, 1)
    tile_copies = "const int tile_copies = quad ? 4 : (pair ? 2 : 1);"
    if source.count(tile_copies) != 1:
        raise RuntimeError("tile-copy anchor changed")
    source = source.replace(
        tile_copies, "const int tile_copies = quad ? 8 : (pair ? 4 : 2);", 1
    )

    header = """    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int warps = blockDim.x / 32;
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    const int batch = blockIdx.x / 4;"""
    dual_header = """    const int lane = threadIdx.x & 31;
    const int physical_warp = threadIdx.x >> 5;
    const int worker = physical_warp >> 4;
    const int warp = physical_warp & 15;
    const int tid = (warp << 5) | lane;
    const int warps = 16;
    cg::cluster_group cluster = cg::this_cluster();
    const int rank = cluster.block_rank();
    const int batch = (blockIdx.x / 4) * 2 + worker;"""
    if source.count(header) != 1:
        raise RuntimeError("thread header anchor changed")
    source = source.replace(header, dual_header, 1)

    shared = """    __shared__ float vectors[max_blocks][storage_band];
    __shared__ float left_projection[4][storage_band];
    __shared__ float right_projection[4][storage_band];
    __shared__ float scalar[4];
    __shared__ float diagonal_tile[4][32][33];
    __shared__ float lower_tile[4][32][33];
    __shared__ float chain_tile[2][32][32];
    __shared__ float chain_h[32];
    __shared__ volatile int ready[32];
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    if (tid < 32) ready[tid] = 0;"""
    dual_shared = """    __shared__ float vectors_storage[2][max_blocks][storage_band];
    __shared__ float left_projection_storage[2][4][storage_band];
    __shared__ float right_projection_storage[2][4][storage_band];
    __shared__ float scalar_storage[2][4];
    __shared__ float diagonal_tile_storage[2][4][32][33];
    __shared__ float lower_tile_storage[2][4][32][33];
    __shared__ float chain_tile_storage[2][2][32][32];
    __shared__ float chain_h_storage[2][32];
    __shared__ volatile int ready_storage[2][32];
    float (*vectors)[storage_band] = vectors_storage[worker];
    float (*left_projection)[storage_band] = left_projection_storage[worker];
    float (*right_projection)[storage_band] = right_projection_storage[worker];
    float* scalar = scalar_storage[worker];
    float (*diagonal_tile)[32][33] = diagonal_tile_storage[worker];
    float (*lower_tile)[32][33] = lower_tile_storage[worker];
    float (*chain_tile)[32][32] = chain_tile_storage[worker];
    float* chain_h = chain_h_storage[worker];
    volatile int* ready = ready_storage[worker];
    volatile int* ready0 = (volatile int*)cluster.map_shared_rank(
        (int*)ready, 0);
    if (tid < 32) ready[tid] = 0;"""
    if source.count(shared) != 1:
        raise RuntimeError("shared-storage anchor changed")
    source = source.replace(shared, dual_shared, 1)

    helper_anchor = "extern \"C\" __global__ __cluster_dims__(4, 1, 1)"
    helper = """static __device__ __forceinline__ void worker_sync(int worker) {
    if (worker == 0)
        asm volatile("bar.sync 1, 512;" ::: "memory");
    else
        asm volatile("bar.sync 2, 512;" ::: "memory");
}

extern "C" __global__ __cluster_dims__(4, 1, 1) __launch_bounds__(1024, 1)"""
    if source.count(helper_anchor) != 1:
        raise RuntimeError("kernel declaration anchor changed")
    source = source.replace(helper_anchor, helper, 1)
    source = source.replace(
        'if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");',
        "worker_sync(worker);",
    )
    source = source.replace("__syncthreads();", "worker_sync(worker);")
    if "__syncthreads();" in source or "bar.sync 1, 512" in source.replace(
        'asm volatile("bar.sync 1, 512;" ::: "memory");', "", 1
    ):
        raise RuntimeError("worker barrier rewrite incomplete")
    return name, source


@lru_cache(maxsize=1)
def dual_kernel():
    name, source = dual_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def chase(matrix, candidate, zero_reflectors=False):
    batch = matrix.shape[0]
    output = matrix.clone()
    factory = torch.zeros if zero_reflectors else torch.empty
    reflectors = factory(
        (batch, 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    if candidate:
        pairs = batch // 2
        if pairs:
            dual_kernel().launch(
                (pairs * 4, 1, 1),
                (1024, 1, 1),
                (output, reflectors),
            )
        if batch & 1:
            sub._e1208_b32_main_kernel().launch(
                (4, 1, 1),
                (1024, 1, 1),
                (output[-1:], reflectors[-1:]),
            )
    else:
        sub._e1208_b32_main_kernel().launch(
            (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
        )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (batch, tiles, tiles), (32, 8, 1), (output, batch)
    )
    sub._e1208_b32_tail_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


def wrapper(matrix):
    global CAPTURE
    if CAPTURE == "request":
        CAPTURE = matrix.clone()
    return chase(matrix, True)


@contextmanager
def patched(candidate, capture=False):
    global CAPTURE
    CAPTURE = "request" if capture else None
    sub._e549_band32_to_tridiagonal_n1024 = wrapper if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def matrix(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def parent(data, candidate, capture=False):
    with patched(candidate, capture):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(base, candidate, pairs=24):
    base()
    candidate()
    torch.cuda.synchronize()
    base_samples, candidate_samples, savings = [], [], []
    for index in range(pairs):
        order = ((0, base), (1, candidate)) if not index & 1 else (
            (1, candidate), (0, base)
        )
        local = {}
        for key, function in order:
            local[key] = elapsed(function)
        base_samples.append(local[0])
        candidate_samples.append(local[1])
        savings.append(local[0] - local[1])
    return {
        "base_median_ms": statistics.median(base_samples),
        "candidate_median_ms": statistics.median(candidate_samples),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base_samples,
        "candidate_samples_ms": candidate_samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    parent(data, False)
    parent(data, True, capture=True)
    exact = CAPTURE
    base = chase(exact, False, True)
    candidate = chase(exact, True, True)
    torch.cuda.synchronize()
    numerical = {
        "matrix_bitwise": bool(torch.equal(base[0], candidate[0])),
        "reflectors_bitwise": bool(torch.equal(base[1], candidate[1])),
        "matrix_max_abs": float((base[0] - candidate[0]).abs().amax()),
        "reflectors_max_abs": float(
            (base[1] - candidate[1]).abs().amax()
        ),
    }
    stage = paired(
        lambda: chase(exact, False), lambda: chase(exact, True), 32
    )
    checker = list(check_implementation(data, parent(data, True)))
    parent_timing = None
    rotations = []
    if checker[0] and stage["paired_saving_median_ms"] >= 0.8:
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 32
        )
        if parent_timing["paired_saving_median_ms"] >= 0.5:
            for rotation in (17, 5907, 99173, 20260703, 3, 5, 11, 42):
                rotated = matrix(rotation)
                check = list(
                    check_implementation(rotated, parent(rotated, True))
                )
                rotations.append({"rotation": rotation, "checker": check})
                if not check[0]:
                    break
    result = {
        "experiment": "E1281 mixed1024 dual-matrix CTA B32 main",
        "submission_sha256": digest(),
        "exact_shape": list(exact.shape),
        "numerical": numerical,
        "stage_timing": stage,
        "checker": checker,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "kill_criterion": "stage saving below 0.8 ms",
        "submission_modified": False,
    }
    result["decision"] = (
        "PROMOTE"
        if len(rotations) == 8
        and all(row["checker"][0] for row in rotations)
        else "NO_GO"
    )
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
