"""E1660: globaltimer ledger for E1632's production B32 tail."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from research import e1659_b32_main_dependency_clock as main_clock
from utils import clear_l2_cache


EXPECTED = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
OUTPUT = ROOT / "results/e1660_b32_tail_dependency_clock.json"
NAME = "e1660_b32_production_tail_dependency_clock"
BEGIN = 510
COLUMNS = 1022 - BEGIN
RANKS = 4
SLOTS = 10


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def instrumented_source():
    source = sub._e1208_b32_tail_source().replace(
        sub._E1208_B32_TAIL_NAME, NAME, 1
    )
    signature = '''    float* __restrict__ matrices,
    float* __restrict__ reflectors
) {'''
    signature_new = '''    float* __restrict__ matrices,
    float* __restrict__ reflectors,
    unsigned long long* __restrict__ timers
) {'''
    if source.count(signature) != 1:
        raise RuntimeError("tail signature changed")
    source = source.replace(signature, signature_new, 1)
    helper_anchor = '''    return value;
}

extern "C"'''
    helper = '''    return value;
}

static __device__ __forceinline__ unsigned long long global_time() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

extern "C"'''
    if source.count(helper_anchor) != 1:
        raise RuntimeError("helper anchor changed")
    source = source.replace(helper_anchor, helper, 1)
    loop = '''    for (int output_column = 510; output_column < n - 2; ++output_column) {
        const int remaining = n - output_column - 2;'''
    loop_new = '''    for (int output_column = 510; output_column < n - 2; ++output_column) {
        const int local_column = output_column - 510;
        const long long timer_base =
            (((long long)batch * 512 + local_column) * 4 + rank) * 10;
        if (tid == 0) timers[timer_base] = global_time();
        const int remaining = n - output_column - 2;'''
    if source.count(loop) != 1:
        raise RuntimeError("tail loop changed")
    source = source.replace(loop, loop_new, 1)
    producer_end = "        // Only rank 0 owns the prefix row/column.\n"
    if source.count(producer_end) != 1:
        raise RuntimeError("producer boundary changed")
    source = source.replace(
        producer_end,
        "        if (tid == 0) timers[timer_base + 1] = global_time();\n\n"
        + producer_end,
        1,
    )
    prefix_end = '''        __syncthreads();

        const int full_groups = (block_count - 1) >> 2;'''
    prefix_timer = '''        __syncthreads();
        if (tid == 0) timers[timer_base + 2] = global_time();

        const int full_groups = (block_count - 1) >> 2;'''
    if source.count(prefix_end) != 1:
        raise RuntimeError("prefix boundary changed")
    source = source.replace(prefix_end, prefix_timer, 1)
    phase_end = '''            }
        }
        if (!diamond_first) cluster.sync();'''
    phase_timer = '''            }
            if (tid == 0) timers[timer_base + 3 + phase] = global_time();
        }
        if (!diamond_first) cluster.sync();
        if (tid == 0) timers[timer_base + 9] = global_time();'''
    if source.count(phase_end) != 1:
        raise RuntimeError("phase boundary changed")
    return source.replace(phase_end, phase_timer, 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(
        sub._fast_nvrtc_compile(instrumented_source(), NAME), NAME
    )


def storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def checkpoint(matrix):
    output = matrix.clone()
    reflectors = storage(matrix)
    sub._e1208_b32_main_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles),
        (32, 8, 1),
        (output, matrix.shape[0]),
    )
    torch.cuda.synchronize()
    return output


@torch.no_grad()
def production(matrix):
    output = matrix.clone()
    reflectors = storage(matrix)
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def instrumented(matrix):
    output = matrix.clone()
    reflectors = storage(matrix)
    timers = torch.zeros(
        (matrix.shape[0], COLUMNS, RANKS, SLOTS),
        device=matrix.device,
        dtype=torch.int64,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors, timers),
    )
    return output, reflectors, timers


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    return float(begin.elapsed_time(end)), output


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    matrix = main_clock.common_band()
    tail_input = checkpoint(matrix)
    baseline = production(tail_input)
    trial = instrumented(tail_input)
    torch.cuda.synchronize()
    equality = {
        "matrix_bitwise": bool(torch.equal(baseline[0], trial[0])),
        "reflectors_bitwise": bool(torch.equal(baseline[1], trial[1])),
        "matrix_max_abs": float((baseline[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((baseline[1] - trial[1]).abs().amax()),
    }
    production_samples = [
        elapsed(lambda: production(tail_input))[0] for _ in range(12)
    ]
    instrumented_samples = [
        elapsed(lambda: instrumented(tail_input))[0] for _ in range(12)
    ]
    timer = trial[2][0].cpu()
    summary = main_clock.summarize(timer, COLUMNS)
    rows = []
    for local_column in range(COLUMNS):
        values = timer[local_column]
        start = min(int(values[rank, 0]) for rank in range(RANKS))
        stop = max(int(values[rank, 9]) for rank in range(RANKS))
        rows.append(
            {
                "output_column": BEGIN + local_column,
                "milliseconds": main_clock.ns(stop - start),
            }
        )
    summary["largest_column_intervals"] = sorted(
        rows, key=lambda row: row["milliseconds"], reverse=True
    )[:10]
    result = {
        "experiment": "E1660 current B32 production-tail dependency clock",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "shape": list(tail_input.shape),
        "output_column_offset": BEGIN,
        "equality": equality,
        "production_median_ms": statistics.median(production_samples),
        "instrumented_median_ms": statistics.median(instrumented_samples),
        "clock_summary": summary,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
