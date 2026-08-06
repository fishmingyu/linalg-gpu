"""E1217: decouple the two n512 lower-chase update subgroups.

NCU on E1216 reports 39% of average warp CPI at CTA barriers.  A paired
cluster8 owner maps warps 0--7 and 8--15 onto disjoint band blocks and disjoint
shared slots, but the production loop still synchronizes all 512 threads.
This candidate gives each 256-thread subgroup its own named barrier while
retaining full-CTA synchronization for the unpaired tail wave.
"""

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
OUTPUT = ROOT / "results/e1217_mixed512_subgroup_barriers.json"
NAME = "e1217_n512_lower_subgroup_barriers"
ORIGINAL = sub._e1214_band32_to_tridiagonal_n512


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = sub._e1214_n512_lower_source().replace(
        sub._E1214_N512_LOWER_NAME, NAME, 1
    )
    warp_sum_end = r'''    return value;
}
'''
    group_sync = warp_sum_end + r'''
static __device__ __forceinline__ void e1217_group_sync(
    bool paired, int subgroup) {
    if (!paired) {
        __syncthreads();
    } else if (subgroup == 0) {
        asm volatile("bar.sync 1, 256;" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 256;" ::: "memory");
    }
}
'''
    if text.count(warp_sum_end) != 1:
        raise RuntimeError("warp-sum anchor changed")
    text = text.replace(warp_sum_end, group_sync, 1)

    start_marker = "        for (int block_wave = rank;"
    end_marker = "        cluster.sync();"
    start = text.index(start_marker)
    end = text.index(end_marker, start)
    segment = text[start:end]
    if segment.count("            __syncthreads();") != 9:
        raise RuntimeError(
            f"update barrier count changed: "
            f"{segment.count('            __syncthreads();')}"
        )
    segment = segment.replace(
        "            __syncthreads();",
        "            e1217_group_sync(paired, subgroup);",
    )
    return text[:start] + segment + text[end:]


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(value):
    sub._e1214_band32_to_tridiagonal_n512 = chase if value else ORIGINAL
    try:
        yield
    finally:
        sub._e1214_band32_to_tridiagonal_n512 = ORIGINAL


@torch.no_grad()
def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_band(data):
    captured = []

    def wrapper(matrix):
        captured.append(matrix.detach().clone())
        return ORIGINAL(matrix)

    sub._e1214_band32_to_tridiagonal_n512 = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e1214_band32_to_tridiagonal_n512 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one lower chase, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    band = capture_band(data)
    baseline = ORIGINAL(band)
    trial = chase(band)
    output = parent(data, True)
    checker = list(check_implementation(data, output))
    diagnostics = {
        "band_shape": list(band.shape),
        "diagonal_max_abs": float(
            (
                baseline[0].diagonal(dim1=-2, dim2=-1)
                - trial[0].diagonal(dim1=-2, dim2=-1)
            ).abs().amax()
        ),
        "subdiagonal_max_abs": float(
            (
                torch.diagonal(baseline[0], offset=-1, dim1=-2, dim2=-1)
                - torch.diagonal(trial[0], offset=-1, dim1=-2, dim2=-1)
            ).abs().amax()
        ),
        "reflector_max_abs": float((baseline[1] - trial[1]).abs().amax()),
    }
    stage = paired(lambda: ORIGINAL(band), lambda: chase(band), 32)
    parent_timing = None
    decision = "NO_GO_STAGE"
    if checker[0] and stage["paired_saving_median_ms"] >= 0.50:
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 40
        )
        decision = (
            "PROMOTE_TO_ROTATIONS"
            if parent_timing["paired_saving_median_ms"] >= 0.40
            else "NO_GO_PARENT"
        )
    result = {
        "experiment": "E1217 mixed512 independent subgroup barriers",
        "submission_sha256": EXPECTED,
        "checker": checker,
        "diagnostics": diagnostics,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
