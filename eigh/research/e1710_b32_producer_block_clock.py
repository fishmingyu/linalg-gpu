"""E1710: current E1688 per-block B32 producer dependency clock.

Split every rank-zero reflector block into previous-column readiness wait,
async tile stage, 64x32 matvec, and normalization/publication.  Instrument
only matrix zero so the arithmetic and cluster protocol remain unchanged.
"""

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
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1710_b32_producer_block_clock.json"
NAME = "e1710_b32_producer_block_clock"
COLUMNS = 894
BLOCKS = 32
SLOTS = 5


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = sub._e1208_b32_main_source().replace(
        sub._E1208_B32_MAIN_NAME, NAME, 1
    )
    signature = '''    float* __restrict__ matrices,
    float* __restrict__ reflectors
) {'''
    signature_new = '''    float* __restrict__ matrices,
    float* __restrict__ reflectors,
    unsigned long long* __restrict__ timers
) {'''
    if text.count(signature) != 1:
        raise RuntimeError("signature anchor")
    text = text.replace(signature, signature_new, 1)
    helper_anchor = '''    return value;
}

extern "C"'''
    helper = '''    return value;
}

static __device__ __forceinline__ unsigned long long e1710_time() {
    unsigned long long value;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(value));
    return value;
}

extern "C"'''
    if text.count(helper_anchor) != 1:
        raise RuntimeError("helper anchor")
    text = text.replace(helper_anchor, helper, 1)

    begin = text.index('        } else {\n            if (rank == 0) {')
    end = text.index(
        '\n        // Prefix update completed concurrently in rank0 warp16.', begin
    )
    producer = text[begin:end]
    loop = '''        for (int block = 1; block < block_count; ++block) {
            const int dependency = min(block + 1, previous_blocks - 1);'''
    loop_new = '''        for (int block = 1; block < block_count; ++block) {
            const long long e1710_base =
                ((long long)output_column * 32 + block) * 5;
            if (batch == 0 && tid == 0)
                timers[e1710_base] = e1710_time();
            const int dependency = min(block + 1, previous_blocks - 1);'''
    if producer.count(loop) != 1:
        raise RuntimeError("loop anchor")
    producer = producer.replace(loop, loop_new, 1)

    ready = '''            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
            const int previous_start = first_support + (block - 1) * bandwidth;'''
    ready_new = '''            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
            if (batch == 0 && tid == 0)
                timers[e1710_base + 1] = e1710_time();
            const int previous_start = first_support + (block - 1) * bandwidth;'''
    if producer.count(ready) != 1:
        raise RuntimeError("ready anchor")
    producer = producer.replace(ready, ready_new, 1)

    staged = '''            __syncwarp();
            {
                const int half_lane = lane & 15;'''
    staged_new = '''            __syncwarp();
            if (batch == 0 && tid == 0)
                timers[e1710_base + 2] = e1710_time();
            {
                const int half_lane = lane & 15;'''
    if producer.count(staged) != 1:
        raise RuntimeError("stage anchor")
    producer = producer.replace(staged, staged_new, 1)

    matvec = '''            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
            if (warp == 0) {
                const int i0 = lane;'''
    matvec_new = '''            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
            if (batch == 0 && tid == 0)
                timers[e1710_base + 3] = e1710_time();
            if (warp == 0) {
                const int i0 = lane;'''
    if producer.count(matvec) != 1:
        raise RuntimeError("matvec anchor")
    producer = producer.replace(matvec, matvec_new, 1)

    normalized = '''            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
            if (tid == 0)
                atomicExch((int*)&produced0[block], epoch + 1);'''
    normalized_new = '''            if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");
            if (batch == 0 && tid == 0)
                timers[e1710_base + 4] = e1710_time();
            if (tid == 0)
                atomicExch((int*)&produced0[block], epoch + 1);'''
    if producer.count(normalized) != 1:
        raise RuntimeError("normalization anchor")
    producer = producer.replace(normalized, normalized_new, 1)
    return text[:begin] + producer + text[end:]


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


def storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def chase(matrix, instrumented):
    reflectors = storage(matrix)
    timers = torch.zeros(
        (COLUMNS, BLOCKS, SLOTS), device=matrix.device, dtype=torch.int64
    )
    if instrumented:
        kernel().launch(
            (matrix.shape[0] * 4, 1, 1),
            (1024, 1, 1),
            (matrix, reflectors, timers),
        )
    else:
        sub._e1208_b32_main_kernel().launch(
            (matrix.shape[0] * 4, 1, 1),
            (1024, 1, 1),
            (matrix, reflectors),
        )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles),
        (32, 8, 1),
        (matrix, matrix.shape[0]),
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (matrix, reflectors),
    )
    return matrix, reflectors, timers


def milliseconds(ticks):
    return ticks / 1.0e6


def summarize(timers):
    rows = []
    for column in range(1, COLUMNS):
        block_count = (1024 - column - 2 + 31) // 32
        for block in range(1, block_count):
            values = [int(x) for x in timers[column, block]]
            if not all(values):
                raise RuntimeError(f"missing timer c={column} b={block}: {values}")
            rows.append({
                "column": column,
                "block": block,
                "wait_ms": milliseconds(values[1] - values[0]),
                "stage_ms": milliseconds(values[2] - values[1]),
                "matvec_ms": milliseconds(values[3] - values[2]),
                "normalize_ms": milliseconds(values[4] - values[3]),
                "total_ms": milliseconds(values[4] - values[0]),
            })
    fields = ("wait_ms", "stage_ms", "matvec_ms", "normalize_ms", "total_ms")
    result = {
        "blocks": len(rows),
        "mean_ms": {
            key: sum(row[key] for row in rows) / len(rows) for key in fields
        },
        "median_ms": {
            key: statistics.median(row[key] for row in rows) for key in fields
        },
        "sum_ms_matrix0": {
            key: sum(row[key] for row in rows) for key in fields
        },
        "quartiles": {},
        "selected": [],
    }
    for label, low, high in (
        ("q0", 1, COLUMNS // 4),
        ("q1", COLUMNS // 4, COLUMNS // 2),
        ("q2", COLUMNS // 2, 3 * COLUMNS // 4),
        ("q3", 3 * COLUMNS // 4, COLUMNS),
    ):
        local = [row for row in rows if low <= row["column"] < high]
        result["quartiles"][label] = {
            key: statistics.median(row[key] for row in local) for key in fields
        }
    for column in (1, 31, 127, 255, 383, 509, 700, 850, 892):
        local = [row for row in rows if row["column"] == column]
        if local:
            result["selected"].append({
                "column": column,
                "block_count": len(local) + 1,
                "median_ms": {
                    key: statistics.median(row[key] for row in local)
                    for key in fields
                },
                "last": local[-1],
            })
    return result


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    band = base.assets.common_band()
    reference = chase(band.clone(), False)
    trial = chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference[:2], trial[:2])
    summary = summarize(trial[2].cpu()) if all((
        equality["matrix_bitwise"], equality["reflectors_bitwise"]
    )) else None
    result = {
        "experiment": "E1710 E1688 B32 producer per-block clock",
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
