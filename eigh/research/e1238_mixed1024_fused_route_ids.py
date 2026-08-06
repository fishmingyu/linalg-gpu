"""E1238: fuse mixed1024 route-id construction and four-way counting.

The mathematical route predicates are unchanged.  This replaces the chain of
small Torch pointwise kernels plus ``bincount`` with one single-program Triton
kernel; packing, every specialist, and the fused terminal scatter are intact.
"""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch
import triton
import triton.language as tl

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "30db6df4f40595e52714820c3755cd32246de0b65dc008c65782af75fd8ca01c"
OUTPUT = ROOT / "results/e1238_mixed1024_fused_route_ids.json"
ORIGINAL = sub._mixed_1024_repeated_partitioned
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


@triton.jit
def fused_route_ids_kernel(
    stats,
    repeated_input,
    route_ids,
    counts,
    batch: tl.constexpr,
    STATS_STRIDE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.arange(0, BLOCK)
    valid = index < batch
    trace = tl.load(stats + index * STATS_STRIDE, mask=valid, other=0.0)
    frobenius_squared = tl.maximum(
        tl.load(stats + index * STATS_STRIDE + 1, mask=valid, other=1.0), 1.0e-30
    )
    minimum = tl.maximum(
        tl.load(stats + index * STATS_STRIDE + 2, mask=valid, other=1.0), 1.0e-30
    )
    maximum = tl.load(stats + index * STATS_STRIDE + 3, mask=valid, other=0.0)
    dynamic = maximum / minimum
    ratio = trace * tl.rsqrt(frobenius_squared)
    repeated = tl.load(repeated_input + index, mask=valid, other=0).to(tl.int1)
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (tl.abs(ratio) < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    route = tl.where(dense, 0, tl.where(clustered, 2, tl.where(repeated, 1, 3)))
    route = route.to(tl.int32)
    tl.store(route_ids + index, route, mask=valid)
    tl.store(counts, tl.sum(tl.where(valid & (route == 0), 1, 0), axis=0))
    tl.store(counts + 1, tl.sum(tl.where(valid & (route == 1), 1, 0), axis=0))
    tl.store(counts + 2, tl.sum(tl.where(valid & (route == 2), 1, 0), axis=0))
    tl.store(counts + 3, tl.sum(tl.where(valid & (route == 3), 1, 0), axis=0))


@torch.no_grad()
def candidate_partition(data, repeated, stats):
    batch = data.shape[0]
    route = torch.empty((batch,), device=data.device, dtype=torch.int32)
    counts_device = torch.empty((4,), device=data.device, dtype=torch.int32)
    fused_route_ids_kernel[(1,)](
        stats,
        repeated,
        route,
        counts_device,
        batch=batch,
        STATS_STRIDE=stats.stride(0),
        BLOCK=triton.next_power_of_2(batch),
        num_warps=4,
        num_stages=1,
    )
    counts = [int(value) for value in counts_device.cpu().tolist()]
    _, order = torch.sort(route)
    packed = data.index_select(0, order)
    starts = [0]
    for count in counts:
        starts.append(starts[-1] + count)
    groups = tuple(
        packed[starts[index] : starts[index + 1]] for index in range(4)
    )
    dense_input, repeated_input, clustered_input, exact_input = groups
    n = data.shape[-1]
    empty_values = data.new_empty((0, n))
    if counts[0]:
        try:
            dense_output = sub._dense_1024_specialized(
                dense_input, low_precision_sign=True
            )
        except torch.linalg.LinAlgError:
            values, vectors = torch.linalg.eigh(dense_input)
            dense_output = (vectors, values)
    else:
        dense_output = (dense_input, empty_values)
    if counts[1]:
        previous = torch.get_float32_matmul_precision()
        try:
            repeated_output = sub.mixed_repeated_krylov_eigh(
                repeated_input, seed_width=112
            )
            torch.set_float32_matmul_precision(previous)
        except torch.linalg.LinAlgError:
            torch.set_float32_matmul_precision(previous)
            values, vectors = torch.linalg.eigh(repeated_input)
            repeated_output = (vectors, values)
    else:
        repeated_output = (repeated_input, empty_values)
    if counts[2]:
        try:
            clustered_output = sub._e549_clustered1024(clustered_input)
        except torch.linalg.LinAlgError:
            values, vectors = torch.linalg.eigh(clustered_input)
            clustered_output = (vectors, values)
    else:
        clustered_output = (clustered_input, empty_values)
    if counts[3]:
        try:
            exact_output = sub._e549_owned_exact1024(exact_input)
        except torch.linalg.LinAlgError:
            values, vectors = torch.linalg.eigh(exact_input)
            exact_output = (vectors, values)
    else:
        exact_output = (exact_input, empty_values)
    return sub._e992_mixed1024_route_scatter(
        (dense_output, repeated_output, clustered_output, exact_output),
        order,
        counts_device,
    )


@contextmanager
def patched(candidate):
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
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=32):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = ((False, "production"), (True, "candidate"))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for enabled, label in order:
            local[label] = elapsed(lambda enabled=enabled: parent(data, enabled))
            samples[label].append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "median_paired_saving_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = matrix()
    production = parent(data, False)
    candidate = parent(data, True)
    equivalence = {
        "q_max_abs": float((production[0] - candidate[0]).abs().amax()),
        "l_max_abs": float((production[1] - candidate[1]).abs().amax()),
    }
    checker = list(check_implementation(data, candidate))
    timing = paired(data)
    rotations = []
    decision = "NO_GO"
    if checker[0] and timing["median_paired_saving_ms"] >= 0.08:
        decision = "ROTATIONS"
        for rotation in ROTATIONS:
            rotated = matrix(rotation)
            output = parent(rotated, True)
            check = list(check_implementation(rotated, output))
            rotations.append({"rotation": rotation, "checker": check})
            if not check[0]:
                decision = "NO_GO_ROTATION"
                break
        else:
            decision = "PROMOTE"
    result = {
        "experiment": "E1238 mixed1024 fused route ids/counts",
        "submission_sha256": EXPECTED,
        "equivalence": equivalence,
        "checker": checker,
        "timing": timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
