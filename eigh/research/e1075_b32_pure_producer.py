"""E1075: release rank 0 after the minimum legal four-block frontier.

All ranks first publish blocks 0/1/2/3; block 0 is an implicit shifted-prefix
dependency even though the explicit chain wait begins at block 1.  Consumers distribute all
complete four-block groups and finally block 0 plus the short tail through a
balanced slot schedule.  Rank 0 performs no tile update in the diamond
region after its single block-0 update.  The existing ready fences and exact tile body are unchanged.
"""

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
from research import e1069_b32_frontier8_balanced as prior
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "9a1cc35524cb061d13a890f97ffa95fe164aed5b95ad11235f93437fc0c82f86"
OUTPUT = ROOT / "results/e1075_b32_pure_producer.json"
NAME = "e1075_b32_continuous_pure_producer"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


class Captured(Exception):
    pass


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def production_source():
    compiler = sub._fast_nvrtc_compile

    def capture(source, name):
        raise Captured(source, name)

    sub._fast_nvrtc_compile = capture
    try:
        sub._e549_band32_n1024_cluster4_kernel.__wrapped__()
    except Captured as result:
        return result.args
    finally:
        sub._fast_nvrtc_compile = compiler


def pure_schedule():
    return """        const int full_groups = (block_count - 1) >> 2;
        const int tail_count = block_count - (full_groups << 2);
        const int consumer_groups = full_groups - 1;
        const int singleton_count = tail_count;
        for (int phase = 0; phase < 5; ++phase) {
            bool active = false;
            bool quad = false;
            bool pair = false;
            bool strided = false;
            int block_base = 0;
            if (diamond_first) {
                if (phase == 0) {
                    active = true;
                    block_base = rank;
                } else if (rank > 0) {
                        const int slot =
                            (phase - 1) * 3 + (rank - 1);
                        if (slot < consumer_groups) {
                            active = true;
                            quad = true;
                            block_base = (slot + 1) << 2;
                        } else {
                            const int item = slot - consumer_groups;
                            active = item >= 0 && item < singleton_count;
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
            const int subgroup =
                quad ? (warp >> 3) : (pair ? (warp >> 4) : 0);
            const int local_warp =
                quad ? (warp & 7) : (pair ? (warp & 15) : warp);
            const int local_warps = quad ? 8 : (pair ? 16 : warps);
            const int tile_copies = quad ? 4 : (pair ? 2 : 1);
            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);"""


def candidate_source():
    source, old_name = production_source()
    source = source.replace(old_name, NAME, 1)
    start = source.index("        const int full_groups =")
    end = source.index("            const int support_start", start)
    old = source[start:end]
    if "consumer_groups = full_groups - 2" not in old:
        raise RuntimeError("balanced schedule anchor changed")
    return source[:start] + pure_schedule() + "\n" + source[end:]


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
    if equality["matrix"]:
        stage = harness.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
        output = parent(matrix, True)
        checker = list(check_implementation(matrix, output)); del output
        if checker[0] and stage["paired_saving_median_ms"] >= 0.15:
            parent_timing = harness.paired(
                lambda: parent(matrix, False), lambda: parent(matrix, True), 20
            )
    result = {
        "experiment": "E1075 B32 minimum frontier-4 with balanced consumers",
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
