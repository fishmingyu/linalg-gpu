"""E1122: replace B32 update-wide CTA barriers with named subgroup barriers.

The live frontier-8 schedule evaluates either four independent 8-warp tile
groups, two independent 16-warp tile groups, or one full-CTA tile group.
All projection/scalar scratch is already indexed by subgroup.  Synchronizing
only the owning subgroup should preserve arithmetic and publication order
while removing the measured cross-subgroup barrier tail.
"""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e1068_b32_diamond_frontier as source_tools
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "228c02f0b00c4676a0ce806055a0b001f0b5761fe5413b1ff89b80dd9b3006a5"
OUTPUT = ROOT / "results/e1122_b32_named_subgroup_barriers.json"
NAME = "e1122_b32_named_subgroup_barriers"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source, old_name = source_tools.production_source()
    source = source.replace(old_name, NAME, 1)
    include_end = source.index("\n", source.index("#include")) + 1
    helper = r'''
static __device__ __forceinline__ void subgroup_sync(
    int subgroup, bool quad, bool pair) {
  if (quad) {
    if (subgroup == 0) __barrier_sync_count(1, 256);
    else if (subgroup == 1) __barrier_sync_count(2, 256);
    else if (subgroup == 2) __barrier_sync_count(3, 256);
    else __barrier_sync_count(4, 256);
  } else if (pair) {
    if (subgroup == 0) __barrier_sync_count(1, 512);
    else __barrier_sync_count(2, 512);
  } else {
    __syncthreads();
  }
}
'''
    source = source[:include_end] + helper + source[include_end:]
    begin = source.index("        const int full_groups =")
    end_anchor = "        if (!diamond_first) cluster.sync();"
    end = source.index(end_anchor, begin)
    segment = source[begin:end]
    count = segment.count("__syncthreads();")
    if count < 8:
        raise RuntimeError(f"unexpected update barrier count: {count}")
    segment = segment.replace(
        "__syncthreads();",
        "subgroup_sync(subgroup, quad, pair);",
    )
    return source[:begin] + segment + source[end:]


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(enabled):
    sub._e549_band32_to_tridiagonal_n1024 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, enabled):
    with patched(enabled):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    trial = chase(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], trial[0])),
        "reflectors": bool(torch.equal(reference[1], trial[1])),
        "matrix_max_abs": float((reference[0] - trial[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - trial[1]).abs().amax()),
        "matrix_nonfinite": int((~torch.isfinite(trial[0])).sum()),
        "reflectors_nonfinite": int((~torch.isfinite(trial[1])).sum()),
    }
    stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    del output
    parent_timing = None
    if (
        equality["matrix"]
        and equality["reflectors"]
        and checker[0]
        and stage["paired_saving_median_ms"] >= 0.10
    ):
        parent_timing = harness.paired(
            lambda: parent(matrix, False),
            lambda: parent(matrix, True),
            20,
        )
    result = {
        "experiment": "E1122 B32 named subgroup barriers",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "stage_timing": stage,
        "parent_checker": checker,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
