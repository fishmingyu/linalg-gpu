"""E1069: balance frontier-8 far updates across the three consumer ranks."""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e1068_b32_diamond_frontier as base
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = base.EXPECTED
OUTPUT = ROOT / "results/e1069_b32_frontier8_balanced.json"
NAME = "e1069_b32_continuous_frontier8_balanced"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def balanced_schedule():
    return """        const int full_groups = (block_count - 1) >> 2;
        const int tail_count = block_count - (full_groups << 2);
        const int consumer_groups = full_groups - 2;
        for (int phase = 0; phase < 6; ++phase) {
            bool active = false;
            bool quad = false;
            bool pair = false;
            bool strided = false;
            int block_base = 0;
            if (diamond_first) {
                if (phase == 0) {
                    active = true;
                    pair = true;
                    strided = true;
                    block_base = rank;
                } else if (rank > 0) {
                    if (phase <= 2) {
                        const int group =
                            2 + (phase - 1) * 3 + (rank - 1);
                        active = group < full_groups;
                        quad = active;
                        block_base = group << 2;
                    }
                    if (!active) {
                        int item = -1;
                        if (consumer_groups == 5 && rank == 3)
                            item = phase - 2;
                        else if (consumer_groups == 4 && rank >= 2)
                            item = 2 * (phase - 2) + (rank - 2);
                        else if (consumer_groups == 3)
                            item = 3 * (phase - 2) + (rank - 1);
                        else if (consumer_groups == 2 && rank == 3)
                            item = phase - 1;
                        active = item >= 0 && item < tail_count;
                        block_base = (full_groups << 2) + item;
                    }
                }
            } else {
                int production_wave = rank;
                #pragma unroll
                for (int prior = 0; prior < phase; ++prior) {
                    if (production_wave < block_count)
                        production_wave +=
                            production_wave + 13 < block_count ? 16 : 4;
                }
                active = production_wave < block_count;
                quad = active && production_wave + 13 < block_count;
                strided = quad;
                block_base = production_wave;
            }
            if (!active) continue;
            const int subgroup = quad ? (warp >> 3) : (pair ? (warp >> 4) : 0);
            const int local_warp = quad ? (warp & 7) : (pair ? (warp & 15) : warp);
            const int local_warps = quad ? 8 : (pair ? 16 : warps);
            const int tile_copies = quad ? 4 : (pair ? 2 : 1);
            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);"""


def candidate_source():
    source, old_name = base.candidate_source(8)
    source = source.replace(old_name, NAME, 1)
    old = base.candidate_schedule(8)
    if source.count(old) != 1:
        raise RuntimeError("frontier-8 schedule anchor changed")
    return source.replace(old, balanced_schedule(), 1)


@functools.cache
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 1024, 32, 64), device=matrix.device)
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@contextmanager
def patched(candidate):
    sub._e549_band32_to_tridiagonal_n1024 = chase if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, candidate):
    with patched(candidate):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    candidate = chase(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], candidate[0])),
        "reflectors": bool(torch.equal(reference[1], candidate[1])),
        "matrix_max_abs": float((reference[0] - candidate[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - candidate[1]).abs().amax()),
    }
    stage = None
    checker = None
    parent_timing = None
    if equality["matrix"] and equality["reflectors"]:
        stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
        output = parent(matrix, True)
        checker = list(check_implementation(matrix, output)); del output
        if checker[0] and stage["paired_saving_median_ms"] >= 0.15:
            parent_timing = harness.paired(
                lambda: parent(matrix, False),
                lambda: parent(matrix, True),
                20,
            )
    result = {
        "experiment": "E1069 balanced frontier-8 B32 continuous diamond",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "stage_timing": stage,
        "parent_checker": checker,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
