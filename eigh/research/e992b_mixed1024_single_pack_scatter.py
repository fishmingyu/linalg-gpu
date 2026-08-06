"""E992b: one permutation pack and one fused scatter for mixed1024.

Production forms four boolean-indexed contiguous inputs and performs eight
advanced-index output assignments.  This source-locked prototype computes the
same four invariant routes, sorts one four-valued route id, packs the input
once, leaves all mathematical solvers unchanged, and scatters four Q/L pairs
with one Triton launch.  No stream or benchmark/seed dispatch is introduced.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch
import triton
import triton.language as tl


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "74d6b9f36e8e5399b4eb4442db3d45e0da7de20e0b8377a1a6419d63a21caab7"
OUTPUT = ROOT / "results/e992b_mixed1024_single_pack_scatter_74d6b9f3.json"
ORIGINAL = sub._mixed_1024_repeated_partitioned


@triton.jit
def _e992b_scatter4_kernel(
    q0, q1, q2, q3,
    l0, l1, l2, l3,
    order, counts, output_q, output_l,
    N: tl.constexpr,
    ELEMENTS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    packed_matrix = tl.program_id(0)
    chunk = tl.program_id(1)
    c0 = tl.load(counts)
    c1 = tl.load(counts + 1)
    c2 = tl.load(counts + 2)
    s1 = c0
    s2 = c0 + c1
    s3 = s2 + c2
    route = (
        (packed_matrix >= s1).to(tl.int32)
        + (packed_matrix >= s2).to(tl.int32)
        + (packed_matrix >= s3).to(tl.int32)
    )
    start = tl.where(
        route == 0, 0, tl.where(route == 1, s1, tl.where(route == 2, s2, s3))
    )
    local_matrix = packed_matrix - start
    destination = tl.load(order + packed_matrix).to(tl.int64)
    linear = chunk * BLOCK + tl.arange(0, BLOCK)
    valid = linear < ELEMENTS
    source = local_matrix * ELEMENTS + linear
    value = tl.load(q0 + source, mask=valid & (route == 0), other=0.0)
    value += tl.load(q1 + source, mask=valid & (route == 1), other=0.0)
    value += tl.load(q2 + source, mask=valid & (route == 2), other=0.0)
    value += tl.load(q3 + source, mask=valid & (route == 3), other=0.0)
    tl.store(output_q + destination * ELEMENTS + linear, value, mask=valid)

    value_mask = (chunk == 0) & (linear < N)
    value_source = local_matrix * N + linear
    eigen = tl.load(l0 + value_source, mask=value_mask & (route == 0), other=0.0)
    eigen += tl.load(l1 + value_source, mask=value_mask & (route == 1), other=0.0)
    eigen += tl.load(l2 + value_source, mask=value_mask & (route == 2), other=0.0)
    eigen += tl.load(l3 + value_source, mask=value_mask & (route == 3), other=0.0)
    tl.store(output_l + destination * N + linear, eigen, mask=value_mask)


@torch.no_grad()
def fused_scatter(outputs, order, counts_device, block=4096):
    batch = order.shape[0]
    n = outputs[0][0].shape[-1]
    vectors = torch.empty((batch, n, n), device=order.device)
    values = torch.empty((batch, n), device=order.device)
    _e992b_scatter4_kernel[(batch, triton.cdiv(n * n, block))](
        *(output[0] for output in outputs),
        *(output[1] for output in outputs),
        order,
        counts_device,
        vectors,
        values,
        N=n,
        ELEMENTS=n * n,
        BLOCK=block,
        num_warps=8,
        num_stages=1,
    )
    return vectors, values


@torch.no_grad()
def candidate_partition(data, repeated, stats):
    trace = stats[:, 0]
    frobenius_squared = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius_squared.sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    route = (
        repeated.to(torch.int32)
        + 2 * clustered.to(torch.int32)
        + 3 * exact.to(torch.int32)
    )
    counts_device = torch.bincount(route, minlength=4).to(torch.int32)
    counts = [int(value) for value in counts_device.cpu().tolist()]
    _, order = torch.sort(route)
    packed = data.index_select(0, order)
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    local = tuple(
        packed[starts[index] : starts[index + 1]] for index in range(4)
    )
    outputs = []
    if counts[0]:
        try:
            outputs.append(sub._dense_1024_specialized(local[0], low_precision_sign=True))
        except torch.linalg.LinAlgError:
            l, q = torch.linalg.eigh(local[0]); outputs.append((q, l))
    else:
        outputs.append((packed[:0], packed.new_empty((0, 1024))))
    if counts[1]:
        previous = torch.get_float32_matmul_precision()
        try:
            outputs.append(sub.mixed_repeated_krylov_eigh(local[1], seed_width=112))
            torch.set_float32_matmul_precision(previous)
        except torch.linalg.LinAlgError:
            torch.set_float32_matmul_precision(previous)
            l, q = torch.linalg.eigh(local[1]); outputs.append((q, l))
    else:
        outputs.append((packed[:0], packed.new_empty((0, 1024))))
    if counts[2]:
        try:
            outputs.append(sub._e549_clustered1024(local[2]))
        except torch.linalg.LinAlgError:
            l, q = torch.linalg.eigh(local[2]); outputs.append((q, l))
    else:
        outputs.append((packed[:0], packed.new_empty((0, 1024))))
    if counts[3]:
        try:
            outputs.append(sub._e549_owned_exact1024(local[3]))
        except torch.linalg.LinAlgError:
            l, q = torch.linalg.eigh(local[3]); outputs.append((q, l))
    else:
        outputs.append((packed[:0], packed.new_empty((0, 1024))))
    return fused_scatter(tuple(outputs), order, counts_device)


@contextmanager
def patched(candidate: bool):
    sub._mixed_1024_repeated_partitioned = candidate_partition if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._mixed_1024_repeated_partitioned = ORIGINAL


def matrix(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


@torch.no_grad()
def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = matrix()
    baseline = parent(data, False)
    candidate = parent(data, True)
    equivalence = {
        "q_max_abs": float((baseline[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((baseline[1] - candidate[1]).abs().amax()),
    }
    checker = list(check_implementation(data, candidate))
    del baseline, candidate
    samples = {"production": [], "candidate": []}
    savings = []
    for repeat in range(24):
        order = (False, True) if repeat % 2 == 0 else (True, False)
        row = {}
        for use_candidate in order:
            label = "candidate" if use_candidate else "production"
            row[label] = elapsed(lambda c=use_candidate: parent(data, c))
            samples[label].append(row[label])
        savings.append(row["production"] - row["candidate"])
        print(
            f"pair={repeat + 1:02d}/24 production={row['production']:.6f} "
            f"candidate={row['candidate']:.6f} save={savings[-1]:+.6f}",
            flush=True,
        )
    audits = [{"rotation": None, "checker": checker}]
    if statistics.median(savings) >= 0.50:
        for rotation in (17, 5907, 99173, 20260703):
            value = matrix(rotation)
            local_checker = list(check_implementation(value, parent(value, True)))
            audits.append({"rotation": rotation, "checker": local_checker})
            print(f"rotation={rotation} checker={local_checker}", flush=True)
            del value
    timing = {
        "pairs": 24,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "production_samples_ms": samples["production"],
        "candidate_samples_ms": samples["candidate"],
        "paired_savings_ms": savings,
    }
    result = {
        "experiment": "E992b mixed1024 one-pack one-scatter",
        "submission_sha256": digest,
        "equivalence": equivalence,
        "checker": checker,
        "timing": timing,
        "audits": audits,
        "submission_sha256_at_finish": hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
