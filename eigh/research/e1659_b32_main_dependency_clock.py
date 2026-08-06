"""E1659: globaltimer ledger for E1632's coupled B32 lower-main DAG."""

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
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
OUTPUT = ROOT / "results/e1659_b32_main_dependency_clock.json"
NAME = "e1659_b32_lower_main_dependency_clock"
COLUMNS = 510
RANKS = 4
SLOTS = 10


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def exact_mask(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return ~(dense | repeated | clustered)


@torch.no_grad()
def common_band():
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    exact = data[exact_mask(data)].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    reduced, _ = sub.dense_to_band32(
        dense, precision="tf32", save_panels=False
    )
    return torch.cat((reduced, exact[native].contiguous()), dim=0)


def instrumented_source():
    source = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    signature = '''    float* __restrict__ matrices,
    float* __restrict__ reflectors
) {'''
    signature_new = '''    float* __restrict__ matrices,
    float* __restrict__ reflectors,
    unsigned long long* __restrict__ timers
) {'''
    if source.count(signature) != 1:
        raise RuntimeError("main signature changed")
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
    loop = '''    for (int output_column = 0; output_column < 510; ++output_column) {
        const int remaining = n - output_column - 2;'''
    loop_new = '''    for (int output_column = 0; output_column < 510; ++output_column) {
        const long long timer_base =
            (((long long)batch * 510 + output_column) * 4 + rank) * 10;
        if (tid == 0) timers[timer_base] = global_time();
        const int remaining = n - output_column - 2;'''
    if source.count(loop) != 1:
        raise RuntimeError("column loop anchor changed")
    source = source.replace(loop, loop_new, 1)
    producer_end = "        // Only rank 0 owns the prefix row/column.\n"
    producer_timer = (
        "        if (tid == 0) timers[timer_base + 1] = global_time();\n\n"
        + producer_end
    )
    if source.count(producer_end) != 1:
        raise RuntimeError("producer end changed")
    source = source.replace(producer_end, producer_timer, 1)
    prefix_end = '''        __syncthreads();

        const int full_groups = (block_count - 1) >> 2;'''
    prefix_timer = '''        __syncthreads();
        if (tid == 0) timers[timer_base + 2] = global_time();

        const int full_groups = (block_count - 1) >> 2;'''
    if source.count(prefix_end) != 1:
        raise RuntimeError("prefix end changed")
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
        raise RuntimeError("phase/final anchor changed")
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
def production(matrix):
    output = matrix.clone()
    reflectors = storage(matrix)
    sub._e1208_b32_main_kernel().launch(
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
    value = float(begin.elapsed_time(end))
    return value, output


def ns(value):
    return float(value) / 1.0e6


def summarize(timer, columns=COLUMNS):
    rows = []
    for column in range(columns):
        values = timer[column]
        slots = [[int(values[rank, slot]) for rank in range(RANKS)] for slot in range(SLOTS)]
        if any(value == 0 for value in slots[0] + slots[1] + slots[2] + slots[9]):
            raise RuntimeError(f"missing mandatory timer at column {column}")
        durations = {
            "producer": ns(max(slots[1]) - min(slots[0])),
            "producer_rank0": ns(slots[1][0] - slots[0][0]),
            "producer_other_max": max(
                ns(slots[1][rank] - slots[0][rank]) for rank in range(1, RANKS)
            ),
            "prefix": ns(max(slots[2]) - min(slots[1])),
        }
        last = list(slots[2])
        for phase in range(6):
            active = [
                rank for rank in range(RANKS) if slots[3 + phase][rank] != 0
            ]
            durations[f"phase{phase}"] = (
                max(ns(slots[3 + phase][rank] - last[rank]) for rank in active)
                if active
                else 0.0
            )
            durations[f"phase{phase}_active_ranks"] = len(active)
            for rank in active:
                last[rank] = slots[3 + phase][rank]
        durations["final"] = max(
            ns(slots[9][rank] - last[rank]) for rank in range(RANKS)
        )
        durations["column_interval"] = ns(max(slots[9]) - min(slots[0]))
        durations["start_skew"] = ns(max(slots[0]) - min(slots[0]))
        durations["end_skew"] = ns(max(slots[9]) - min(slots[9]))
        rows.append({"column_index": column, **durations})
    fields = tuple(key for key in rows[0] if key != "column_index")
    medians = {
        field: statistics.median(row[field] for row in rows) for field in fields
    }
    means = {
        field: sum(row[field] for row in rows) / len(rows) for field in fields
    }
    return {
        "medians_ms": medians,
        "means_ms": means,
        "ranges": {
            label: {
                field: statistics.median(row[field] for row in rows[low:high])
                for field in fields
            }
            for label, low, high in (
                ("quartile0", 0, columns // 4),
                ("quartile1", columns // 4, columns // 2),
                ("quartile2", columns // 2, 3 * columns // 4),
                ("quartile3", 3 * columns // 4, columns),
            )
        },
        "selected_columns": [
            rows[index]
            for index in sorted(set(
                (0, 1, 2, 15, 31, 63, columns // 4,
                 columns // 2, 3 * columns // 4, columns - 2, columns - 1)
            ))
            if 0 <= index < columns
        ],
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    matrix = common_band()
    baseline = production(matrix)
    trial = instrumented(matrix)
    torch.cuda.synchronize()
    equality = {
        "matrix_bitwise": bool(torch.equal(baseline[0], trial[0])),
        "reflectors_bitwise": bool(torch.equal(baseline[1], trial[1])),
        "matrix_max_abs": float((baseline[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((baseline[1] - trial[1]).abs().amax()),
    }
    production_samples = [elapsed(lambda: production(matrix))[0] for _ in range(12)]
    instrumented_samples = [elapsed(lambda: instrumented(matrix))[0] for _ in range(12)]
    timer = trial[2][0].cpu()
    summary = summarize(timer)
    rows = []
    # Keep only the real ten largest column intervals; avoid storing all 510 rows.
    for column in range(COLUMNS):
        values = timer[column]
        start = min(int(values[rank, 0]) for rank in range(RANKS))
        stop = max(int(values[rank, 9]) for rank in range(RANKS))
        rows.append({"column": column, "milliseconds": ns(stop - start)})
    summary["largest_column_intervals"] = sorted(
        rows, key=lambda row: row["milliseconds"], reverse=True
    )[:10]
    result = {
        "experiment": "E1659 current B32 lower-main dependency clock",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "shape": list(matrix.shape),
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
