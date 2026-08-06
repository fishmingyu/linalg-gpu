"""E1309: default-queue persistent helpers for mixed1024 B32 main.

Sixteen dependent CTAs conservatively occupy part of the capacity left by the
31xcluster4 primary grid.  For columns 0..508, a rotating 16/31 matrices offload the
production quad update for blocks 8..11.  The primary rank-0 chain waits on
the helper only when the following column actually consumes those blocks.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e929_mixed1024_wavefront_b32 as route
from research.e1308_b32_helper_throughput import SOURCE as HELPER_BASE
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1486741225c9411a05ddab70ad437f951248459dc765375da1257b6b30f5bed4"
OUTPUT = ROOT / "results/e1309_b32_persistent_helper_protocol.json"
MAIN_NAME = "e1309_b32_lower_main_primary"
HELPER_NAME = "e1309_b32_lower_main_helper16"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
HELPER_LIMIT = 16


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def main_source() -> str:
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, MAIN_NAME, 1
    )
    signature = """    float* __restrict__ matrices,
    float* __restrict__ reflectors
) {"""
    replacement = """    float* __restrict__ matrices,
    float* __restrict__ reflectors,
    volatile int* __restrict__ helper_ready,
    volatile int* __restrict__ helper_done,
    int matrix_count,
    int helper_count
) {"""
    if source.count(signature) != 1:
        raise RuntimeError("main signature changed")
    source = source.replace(signature, replacement, 1)
    entry = """    const int rank = cluster.block_rank();
    const int batch = blockIdx.x / 4;"""
    entry_new = """    const int rank = cluster.block_rank();
    if (tid == 0)
        asm volatile("griddepcontrol.launch_dependents;" :::);
    const int batch = blockIdx.x / 4;"""
    if source.count(entry) != 1:
        raise RuntimeError("main entry changed")
    source = source.replace(entry, entry_new, 1)
    epoch = """        const int epoch = output_column;
"""
    ownership = """        const int epoch = output_column;
        const int unassisted = matrix_count - helper_count;
        const int rotation = (unassisted * output_column) % matrix_count;
        int helper_index = batch - rotation;
        if (helper_index < 0) helper_index += matrix_count;
        const bool helper_assisted =
            output_column + 1 < 510 && helper_index < helper_count;
"""
    if source.count(epoch) != 1:
        raise RuntimeError("main epoch changed")
    source = source.replace(epoch, ownership, 1)
    dependency = """            const int dependency = min(block + 1, previous_blocks - 1);
            if (tid == 0) {
                while (atomicAdd((int*)&ready0[dependency], 0) < epoch)
                    __nanosleep(64);
            }
"""
    dependency_new = """            const int dependency = min(block + 1, previous_blocks - 1);
            if (tid == 0) {
                const int previous_column = output_column - 1;
                const int previous_rotation =
                    (unassisted * previous_column) % matrix_count;
                int previous_helper = batch - previous_rotation;
                if (previous_helper < 0) previous_helper += matrix_count;
                const bool previous_assisted = previous_helper < helper_count;
                if (previous_assisted && dependency >= 8 && dependency <= 11) {
                    const int slot = previous_column * matrix_count + batch;
                    while (helper_done[slot] < output_column)
                        __nanosleep(64);
                } else {
                    while (atomicAdd((int*)&ready0[dependency], 0) < epoch)
                        __nanosleep(64);
                }
            }
"""
    if source.count(dependency) != 1:
        raise RuntimeError("main dependency changed")
    source = source.replace(dependency, dependency_new, 1)
    chain_end = """            __syncthreads();
        }

        // Only rank 0 owns the prefix row/column."""
    chain_publish = """            __syncthreads();
        }
        if (helper_assisted && rank == 0 && tid == 0) {
            __threadfence();
            helper_ready[output_column * matrix_count + batch] = output_column + 1;
        }

        // Only rank 0 owns the prefix row/column."""
    if source.count(chain_end) != 1:
        raise RuntimeError(f"main chain end changed {source.count(chain_end)}")
    source = source.replace(chain_end, chain_publish, 1)
    active = """            if (!active) continue;
            const int subgroup ="""
    skip = """            if (helper_assisted && rank == 1 && phase == 1)
                active = false;
            if (!active) continue;
            const int subgroup ="""
    if source.count(active) != 1:
        raise RuntimeError("main active boundary changed")
    return source.replace(active, skip, 1)


def helper_source() -> str:
    source = HELPER_BASE.replace(
        "e1308_b32_four_far_updates_persistent28", HELPER_NAME, 1
    ).replace("constexpr int END = 510;", "constexpr int END = 509;", 1)
    signature = """    float* __restrict__ matrices,
    const float* __restrict__ reflectors) {"""
    signature_new = """    float* __restrict__ matrices,
    const float* __restrict__ reflectors,
    const volatile int* __restrict__ helper_ready,
    volatile int* __restrict__ helper_done,
    int matrix_count,
    int helper_count) {"""
    if source.count(signature) != 1:
        raise RuntimeError("helper signature changed")
    source = source.replace(signature, signature_new, 1)
    fixed = """  const int matrix = blockIdx.x;
  const int tid = threadIdx.x;"""
    dynamic = """  const int helper = blockIdx.x;
  const int tid = threadIdx.x;"""
    if source.count(fixed) != 1:
        raise RuntimeError("helper matrix entry changed")
    source = source.replace(fixed, dynamic, 1)
    bases = """  const long long matrix_base = (long long)matrix * N * N;
  const long long reflector_base =
      (long long)matrix * N * MAX_BLOCKS * STORAGE;
"""
    if source.count(bases) != 1:
        raise RuntimeError("helper fixed bases changed")
    source = source.replace(bases, "", 1)
    loop = """  for (int output_column = 0; output_column < END; ++output_column) {
    const int block = 8 + subgroup;"""
    loop_new = """  for (int output_column = 0; output_column < END; ++output_column) {
    const int unassisted = matrix_count - helper_count;
    const int matrix =
        (helper + unassisted * output_column) % matrix_count;
    const int slot = output_column * matrix_count + matrix;
    if (tid == 0) {
      while (helper_ready[slot] < output_column + 1) __nanosleep(64);
    }
    __syncthreads();
    const long long matrix_base = (long long)matrix * N * N;
    const long long reflector_base =
        (long long)matrix * N * MAX_BLOCKS * STORAGE;
    const int block = 8 + subgroup;"""
    if source.count(loop) != 1:
        raise RuntimeError("helper loop changed")
    source = source.replace(loop, loop_new, 1)
    tail = """    __syncthreads();
  }
}
"""
    tail_new = """    __syncthreads();
    if (tid == 0) {
      __threadfence();
      helper_done[slot] = output_column + 1;
    }
    __syncthreads();
  }
}
"""
    if source.count(tail) != 1:
        raise RuntimeError(f"helper tail changed {source.count(tail)}")
    return source.replace(tail, tail_new, 1)


@sub.memo(maxsize=1)
def main_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(main_source(), MAIN_NAME), MAIN_NAME)


@sub.memo(maxsize=1)
def helper_kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(helper_source(), HELPER_NAME), HELPER_NAME
    )


@torch.no_grad()
def candidate(matrix: torch.Tensor):
    batch = matrix.shape[0]
    # NCU reports at most 36 resident cluster slots.  The first 28-CTA
    # prototype exactly filled the nominal 152 SM count but deadlocked under
    # real cluster placement.  Sixteen leaves twelve SMs of scheduling margin.
    helper_count = min(HELPER_LIMIT, max(0, batch - 1))
    if helper_count == 0:
        return ORIGINAL(matrix)
    output = matrix.clone()
    reflectors = torch.empty(
        (batch, 1024, 32, 64), device=matrix.device, dtype=torch.float32
    )
    protocol = torch.zeros(
        (2, 509, batch), device=matrix.device, dtype=torch.int32
    )
    ready, done = protocol[0], protocol[1]
    # Both modules must be compiled/loaded before the producer launch.  A
    # first-time module load after launch can synchronize the context while
    # the producer is already waiting for the not-yet-launched helper.
    primary = main_kernel()
    helper = helper_kernel()
    primary.launch(
        (batch * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors, ready, done, batch, helper_count),
    )
    helper.launch_pdl(
        (helper_count, 1, 1),
        (1024, 1, 1),
        (output, reflectors, ready, done, batch, helper_count),
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (batch, tiles, tiles), (32, 8, 1), (output, batch)
    )
    sub._e1208_b32_tail_kernel().launch(
        (batch * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


def elapsed(function) -> float:
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(base, trial, pairs: int):
    base(); trial(); trial(); base(); torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        arms = (("base", base), ("trial", trial))
        if index & 1:
            arms = arms[::-1]
        rows.append({name: elapsed(fn) for name, fn in arms})
    savings = [row["base"] - row["trial"] for row in rows]
    return {
        "base_median_ms": statistics.median(r["base"] for r in rows),
        "candidate_median_ms": statistics.median(r["trial"] for r in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(x > 0 for x in savings),
        "pairs": pairs,
        "samples": rows,
        "savings_ms": savings,
    }


@contextmanager
def patched(enabled: bool):
    sub._e549_band32_to_tridiagonal_n1024 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = route.matrix_for()
    band = route.common_band(data)
    baseline = ORIGINAL(band)
    trial = candidate(band)
    equality = {
        "matrix": bool(torch.equal(baseline[0], trial[0])),
        "reflectors": bool(torch.equal(baseline[1], trial[1])),
        "matrix_max_abs": float((baseline[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((baseline[1] - trial[1]).abs().amax()),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "reflectors_nonfinite": int((~torch.isfinite(trial[1])).sum()),
    }
    stage = paired(lambda: ORIGINAL(band), lambda: candidate(band), 24)
    with patched(True):
        parent_output = sub.custom_kernel(data)
    checker = list(check_implementation(data, parent_output))
    parent = None
    if checker[0] and stage["paired_saving_median_ms"] >= 0.5:
        def parent_call(enabled: bool):
            with patched(enabled):
                return sub.custom_kernel(data)
        parent = paired(
            lambda: parent_call(False),
            lambda: parent_call(True),
            16,
        )
    result = {
        "experiment": "E1309 B32 persistent helper ready/done protocol",
        "submission_sha256": EXPECTED,
        "band_shape": list(band.shape),
        "equality": equality,
        "stage": stage,
        "checker": checker,
        "parent": parent,
        "decision": "STAGE_GO" if checker[0] and stage["paired_saving_median_ms"] >= 0.5 else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
