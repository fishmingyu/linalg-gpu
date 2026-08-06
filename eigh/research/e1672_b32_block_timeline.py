"""E1672: block-level producer/consumer timeline for E1669/E1670 B32 chase."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from research import e1670_b32_reader_scoped_acquire as base
from research.e1661_b32_prefix_producer_overlap import difference


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "fe669bf9d951518e6ced2bcac1f1cb4b5c15386ab98d597c1f421d58e440b6ec"
OUTPUT = ROOT / "results/e1672_b32_block_timeline.json"
NAME = "e1672_b32_lower_main_block_timeline"
COLUMNS = 510
SLOTS = 97


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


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
        raise RuntimeError("E1672 signature changed")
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
        raise RuntimeError("E1672 helper anchor changed")
    source = source.replace(helper_anchor, helper, 1)

    loop = '''    for (int output_column = 0; output_column < 510; ++output_column) {
        const int remaining = n - output_column - 2;'''
    loop_new = '''    for (int output_column = 0; output_column < 510; ++output_column) {
        const long long timer_base = (long long)output_column * 97;
        if (batch == 0 && rank == 0 && tid == 0)
            timers[timer_base] = global_time();
        const int remaining = n - output_column - 2;'''
    if source.count(loop) != 1:
        raise RuntimeError("E1672 loop anchor changed")
    source = source.replace(loop, loop_new, 1)

    publish0 = (
        "        if (tid == 0) atomicExch((int*)&produced0[0], epoch + 1);"
    )
    publish0_new = '''        if (tid == 0) {
            atomicExch((int*)&produced0[0], epoch + 1);
            if (batch == 0) timers[timer_base + 1] = global_time();
        }'''
    if source.count(publish0) != 1:
        raise RuntimeError("E1672 first publication changed")
    source = source.replace(publish0, publish0_new, 1)

    publish = '''            if (tid == 0)
                atomicExch((int*)&produced0[block], epoch + 1);'''
    publish_new = '''            if (tid == 0) {
                atomicExch((int*)&produced0[block], epoch + 1);
                if (batch == 0)
                    timers[timer_base + 1 + block] = global_time();
            }'''
    if source.count(publish) != 1:
        raise RuntimeError("E1672 publication changed")
    source = source.replace(publish, publish_new, 1)

    copy_end = '''                }
                __syncthreads();
            }

            {'''
    copy_end_new = '''                }
                __syncthreads();
                if (batch == 0 && local_warp == 0 && lane == 0)
                    timers[timer_base + 33 + block] = global_time();
            }

            {'''
    if source.count(copy_end) != 1:
        raise RuntimeError(f"E1672 consumer begin changed: {source.count(copy_end)}")
    source = source.replace(copy_end, copy_end_new, 1)

    update_end = '''            __syncthreads();
            if (diamond_first) {
                __threadfence();'''
    update_end_new = '''            __syncthreads();
            if (batch == 0 && local_warp == 0 && lane == 0)
                timers[timer_base + 65 + block] = global_time();
            if (diamond_first) {
                __threadfence();'''
    if source.count(update_end) != 1:
        raise RuntimeError("E1672 consumer completion changed")
    source = source.replace(update_end, update_end_new, 1)
    identity_end = '''                if (diamond_first) {
                    __syncthreads();
                    __threadfence();'''
    identity_end_new = '''                if (batch == 0 && local_warp == 0 && lane == 0)
                    timers[timer_base + 65 + block] = global_time();
                if (diamond_first) {
                    __syncthreads();
                    __threadfence();'''
    if source.count(identity_end) != 1:
        raise RuntimeError("E1672 identity completion changed")
    return source.replace(identity_end, identity_end_new, 1)


@functools.cache
def kernel():
    source = instrumented_source()
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def chase(matrix, instrumented):
    output = matrix
    reflectors = base.storage(matrix)
    timers = torch.zeros((COLUMNS, SLOTS), device=matrix.device, dtype=torch.int64)
    if instrumented:
        kernel().launch(
            (matrix.shape[0] * 4, 1, 1),
            (1024, 1, 1),
            (output, reflectors, timers),
        )
    else:
        sub._e1208_b32_main_kernel().launch(
            (matrix.shape[0] * 4, 1, 1),
            (1024, 1, 1),
            (output, reflectors),
        )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles), (32, 8, 1), (output, matrix.shape[0])
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors, timers


def ms(ticks):
    return float(ticks) / 1.0e6


def summarize(timers):
    rows = []
    for column in range(1, COLUMNS):
        block_count = (1024 - column - 2 + 31) // 32
        t0 = int(timers[column, 0])
        producer = [int(x) for x in timers[column, 1 : 1 + block_count]]
        begin = [int(x) for x in timers[column, 33 : 33 + block_count]]
        done = [int(x) for x in timers[column, 65 : 65 + block_count]]
        if not t0 or any(x == 0 for x in producer + begin + done):
            raise RuntimeError(f"missing timer at column {column}")
        rows.append({
            "column": column,
            "blocks": block_count,
            "producer_last_ms": ms(max(producer) - t0),
            "consumer_last_ms": ms(max(done) - t0),
            "consumer_tail_ms": ms(max(done) - max(producer)),
            "publish_to_begin_median_ms": statistics.median(
                ms(b - p) for p, b in zip(producer, begin)
            ),
            "update_median_ms": statistics.median(
                ms(d - b) for b, d in zip(begin, done)
            ),
            "update_max_ms": max(ms(d - b) for b, d in zip(begin, done)),
            "critical_block": max(range(block_count), key=lambda b: done[b]),
        })
    fields = tuple(key for key in rows[0] if key not in ("column", "blocks", "critical_block"))
    return {
        "medians": {field: statistics.median(row[field] for row in rows) for field in fields},
        "quartiles": {
            label: {field: statistics.median(row[field] for row in rows[lo:hi]) for field in fields}
            for label, lo, hi in (
                ("q0", 0, len(rows) // 4),
                ("q1", len(rows) // 4, len(rows) // 2),
                ("q2", len(rows) // 2, 3 * len(rows) // 4),
                ("q3", 3 * len(rows) // 4, len(rows)),
            )
        },
        "selected": [row for row in rows if row["column"] in (1, 2, 15, 31, 63, 127, 255, 383, 509)],
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    band = base.assets.common_band()
    reference = chase(band.clone(), False)
    trial = chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference[:2], trial[:2])
    summary = (
        summarize(trial[2].cpu())
        if equality["matrix_bitwise"] and equality["reflectors_bitwise"]
        else None
    )
    result = {
        "experiment": "E1672 B32 block timeline",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality": equality,
        "summary": summary,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
