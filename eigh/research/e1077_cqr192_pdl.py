"""E1077: per-matrix-ready PDL overlap for the six nearrank CQR192 calls."""

from __future__ import annotations

from contextlib import contextmanager
import functools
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
EXPECTED = "9a1cc35524cb061d13a890f97ffa95fe164aed5b95ad11235f93437fc0c82f86"
OUTPUT = ROOT / "results/e1077_cqr192_pdl.json"
POTRF_NAME = "e1077_potrf192_pdl_ready"
TRSM_NAME = "e1077_right_trsm192_pdl_wait"
ORIGINAL = sub._rankdef_cqr192


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def potrf_source():
    source = (
        sub._N160_PACKED_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 192;")
        .replace("potrf160_packed_shared_full_output", POTRF_NAME)
        .replace("right_trsm160_packed_block16_rows32", "e1077_unused_trsm192")
    )
    signature = "    float ridge) {"
    if source.count(signature) != 1:
        raise RuntimeError("POTRF signature changed")
    source = source.replace(
        signature, "    float ridge, unsigned long long* __restrict__ ready) {", 1
    )
    entry = "  if (matrix_id >= batch) return;\n"
    if source.count(entry) != 2:
        raise RuntimeError("POTRF entry count changed")
    position = source.index(entry, source.index(POTRF_NAME))
    source = (
        source[: position + len(entry)]
        + '  if (tid == 0) asm volatile('
        + '"griddepcontrol.launch_dependents;":::);\n'
        + source[position + len(entry) :]
    )
    tail = """    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;
  }
}"""
    replacement = """    destination[index] = row >= column ? factor[pidx(row, column)] : 0.0f;
  }
  __threadfence();
  __syncthreads();
  if (tid == 0) ready[matrix_id] = 1ULL;
}"""
    if source.count(tail) != 1:
        raise RuntimeError("POTRF tail changed")
    return source.replace(tail, replacement, 1)


def trsm_source():
    source = (
        sub._N160_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", "constexpr int N = 192;")
        .replace("right_trsm160_block16_rows32", TRSM_NAME)
    )
    signature = "    int rows)\n{"
    position = source.index(signature, source.index(TRSM_NAME))
    replacement = "    int rows, const unsigned long long* __restrict__ ready)\n{"
    source = source[:position] + replacement + source[position + len(signature):]
    entry = "    if (matrix_id >= batch) return;\n"
    position = source.index(entry, source.index(TRSM_NAME))
    wait = """  if (tid == 0) {
    volatile const unsigned long long* flag = ready + matrix_id;
    while (*flag == 0ULL) __nanosleep(64);
  }
  __syncthreads();
"""
    return source[: position + len(entry)] + wait + source[position + len(entry) :]


@functools.cache
def kernels():
    return (
        sub.CUDAKernel(sub._fast_nvrtc_compile(potrf_source(), POTRF_NAME), POTRF_NAME),
        sub.CUDAKernel(sub._fast_nvrtc_compile(trsm_source(), TRSM_NAME), TRSM_NAME),
    )


@torch.no_grad()
def candidate(matrix, *, ridge=1.0e-6, gram_precision="highest"):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    batch, rows, _ = matrix.shape
    lower = torch.empty_like(gram)
    output = torch.empty_like(matrix)
    ready = torch.zeros((batch,), device=matrix.device, dtype=torch.int64)
    potrf, trsm = kernels()
    potrf.launch(
        (batch, 1, 1),
        (256, 1, 1),
        (gram, lower, batch, float(ridge), ready),
        shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
    )
    trsm.launch_pdl(
        (batch, (rows + 31) // 32, 1),
        (256, 1, 1),
        (matrix, lower, output, batch, rows, ready),
        shared_mem=192 * 33 * 4,
    )
    return output


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs=20):
    old(); new(); new(); old(); torch.cuda.synchronize()
    rows = []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        rows.append(row)
    savings = [row["old"] - row["new"] for row in rows]
    return {
        "old_median_ms": statistics.median(row["old"] for row in rows),
        "new_median_ms": statistics.median(row["new"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "rows": rows,
    }


@contextmanager
def patched(enabled):
    sub._rankdef_cqr192 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._rankdef_cqr192 = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        60, 1024, 0, benchmark_input_seed(770005), "nearrank"
    )
    captured = []

    def capture(value, **kwargs):
        captured.append((value.detach().clone(), dict(kwargs)))
        return ORIGINAL(value, **kwargs)

    sub._rankdef_cqr192 = capture
    try:
        baseline = sub.custom_kernel(data)
    finally:
        sub._rankdef_cqr192 = ORIGINAL
    baseline_checker = list(check_implementation(data, baseline)); del baseline
    calls = []
    for index, (value, kwargs) in enumerate(captured):
        reference = ORIGINAL(value, **kwargs)
        trial = candidate(value, **kwargs)
        calls.append({
            "index": index,
            "shape": list(value.shape),
            "bitwise_equal": bool(torch.equal(reference, trial)),
            "max_abs": float((reference - trial).abs().amax()),
            "timing": paired(
                lambda value=value, kwargs=kwargs: ORIGINAL(value, **kwargs),
                lambda value=value, kwargs=kwargs: candidate(value, **kwargs),
                16,
            ),
        })
        print(calls[-1], flush=True)
    output = parent(data, True)
    parent_checker = list(check_implementation(data, output)); del output
    parent_timing = None
    if parent_checker[0] and all(row["bitwise_equal"] for row in calls):
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 24
        )
    result = {
        "experiment": "E1077 nearrank CQR192 per-matrix PDL",
        "submission_sha256": EXPECTED,
        "baseline_checker": baseline_checker,
        "call_count": len(calls),
        "calls": calls,
        "parent_checker": parent_checker,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
