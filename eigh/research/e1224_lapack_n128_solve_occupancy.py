"""E1224: sweep min-block launch bounds for the latency-bound n128 solve."""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "25b78b03959d3176e50e68bc80ec2ab1b5a6ca3f647ee2dd9046e7668c62529b"
OUTPUT = ROOT / "results/e1224_lapack_n128_solve_occupancy.json"
ORIGINAL_ACCESSOR = sub._e196_lapack_n128_solve_kernel


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def solve_source(min_blocks):
    old_name = sub._E196_N128_SOLVE_NAME
    name = f"e1224_lapack_n128_solve_mb{min_blocks}"
    source = sub._e196_lapack_n128_solve_source().replace(old_name, name, 1)
    old_bound = "__launch_bounds__(256,2)"
    new_bound = f"__launch_bounds__(256,{min_blocks})"
    if source.count(old_bound) != 1:
        raise RuntimeError("n128 solve launch bound changed")
    source = source.replace(old_bound, new_bound, 1)
    anchor = """  const int tid = threadIdx.x;
  constexpr int first_row = 0;"""
    wait = """  const int tid = threadIdx.x;
  if (tid == 0) {
    volatile unsigned long long* ready = timers + matrix_id * 5 + 4;
    while (*ready == 0ULL) __nanosleep(64);
  }
  __syncthreads();
  constexpr int first_row = 0;"""
    if source.count(anchor) != 1:
        raise RuntimeError("n128 solve PDL wait anchor changed")
    return source.replace(anchor, wait, 1), name


@functools.cache
def candidate_kernel(min_blocks):
    source, name = solve_source(min_blocks)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@contextmanager
def patched(min_blocks):
    if min_blocks is None:
        yield
        return
    sub._e196_lapack_n128_solve_kernel = lambda: candidate_kernel(min_blocks)
    try:
        yield
    finally:
        sub._e196_lapack_n128_solve_kernel = ORIGINAL_ACCESSOR


@torch.no_grad()
def leaf(data, min_blocks):
    with patched(min_blocks):
        return sub._e196_lapack_n128_leaf_eigh(data)


@torch.no_grad()
def parent(data, min_blocks):
    with patched(min_blocks):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_leaves(data):
    captured = []
    original = sub._e196_lapack_n128_leaf_eigh

    def wrapper(value):
        if value.shape[0] > 16 and not captured:
            captured.append(value.detach().clone())
        return original(value)

    sub._e196_lapack_n128_leaf_eigh = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e196_lapack_n128_leaf_eigh = original
    if len(captured) != 1:
        raise RuntimeError(f"leaf capture count {len(captured)}")
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    leaves = capture_leaves(data)
    baseline = leaf(leaves, None)
    rows = {}
    for min_blocks in (3, 4):
        label = f"mb{min_blocks}"
        try:
            candidate = leaf(leaves, min_blocks)
            checker = list(check_implementation(leaves, candidate))
            timing = paired(
                lambda: leaf(leaves, None),
                lambda min_blocks=min_blocks: leaf(leaves, min_blocks),
                24,
            )
            rows[label] = {
                "checker": checker,
                "values_max_abs": float((baseline[1] - candidate[1]).abs().amax()),
                "timing": timing,
            }
        except Exception as error:
            torch.cuda.synchronize()
            rows[label] = {"error": f"{type(error).__name__}: {error}"}
    eligible = [
        (row["timing"]["paired_saving_median_ms"], label)
        for label, row in rows.items()
        if row.get("checker", [False])[0]
        and row["timing"]["paired_saving_median_ms"] >= 0.30
    ]
    parent_timing = None
    parent_checker = None
    selected = None
    decision = "NO_GO_LEAF"
    if eligible:
        _, selected = max(eligible)
        min_blocks = int(selected[2:])
        candidate = parent(data, min_blocks)
        parent_checker = list(check_implementation(data, candidate))
        if parent_checker[0]:
            parent_timing = paired(
                lambda: parent(data, None),
                lambda: parent(data, min_blocks),
                32,
            )
            decision = (
                "PROMOTE_TO_ROTATIONS"
                if parent_timing["paired_saving_median_ms"] >= 0.25
                else "NO_GO_PARENT"
            )
        else:
            decision = "NO_GO_PARENT_CORRECTNESS"
    result = {
        "experiment": "E1224 LAPACK n128 solve occupancy sweep",
        "submission_sha256": EXPECTED,
        "leaf_shape": list(leaves.shape),
        "variants": rows,
        "selected": selected,
        "parent_checker": parent_checker,
        "parent_timing": parent_timing,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
