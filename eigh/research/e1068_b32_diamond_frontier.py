"""E1068: sweep the rank-0 release frontier in the continuous B32 diamond.

Production releases rank 0 after spatial blocks 0:16.  The exact dependency
only requires the next-column producer to observe blocks one and two before
it starts, then block k+1 before reflector k.  Frontiers four and eight are
therefore legal and may rebalance the serial producer against ranks 1--3.
Tile arithmetic, update order within each tile, and publication fences remain
unchanged, so a candidate must reproduce both stage outputs bitwise.
"""

from __future__ import annotations

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as harness
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e216664bd27f3109e14bbc0d2aec2879be2702a13054fcb4ec5cefb781e93a9"
OUTPUT = ROOT / "results/e1068_b32_diamond_frontier.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


class Captured(Exception):
    pass


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def production_source():
    compile_original = sub._fast_nvrtc_compile

    def capture(source, name):
        raise Captured(source, name)

    sub._fast_nvrtc_compile = capture
    try:
        sub._e549_band32_n1024_cluster4_kernel.__wrapped__()
    except Captured as result:
        return result.args
    finally:
        sub._fast_nvrtc_compile = compile_original


def schedule_anchor():
    return """        const int full_groups = (block_count - 1) >> 2;
        const int tail_count = block_count - (full_groups << 2);
        for (int phase = 0; phase < 5; ++phase) {
            bool active = false;
            bool quad = false;
            bool strided = false;
            int block_base = 0;
            if (diamond_first) {
                if (phase == 0) {
                    active = true;
                    quad = true;
                    strided = true;
                    block_base = rank;
                } else if ((phase == 1 || phase == 2) && rank > 0) {
                    const int group = 4 + (phase - 1) * 3 + (rank - 1);
                    active = group < full_groups;
                    quad = active;
                    block_base = group << 2;
                } else if (phase == 3 && rank > 0) {
                    const int item = rank - 1;
                    active = item < min(tail_count, 3);
                    block_base = (full_groups << 2) + item;
                } else if (phase == 4 && rank == 1 && tail_count == 4) {
                    active = true;
                    block_base = (full_groups << 2) + 3;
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
            const int subgroup = quad ? (warp >> 3) : 0;
            const int local_warp = quad ? (warp & 7) : warp;
            const int local_warps = quad ? 8 : warps;
            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);"""


def candidate_schedule(frontier):
    if frontier not in (4, 8):
        raise ValueError(frontier)
    group_start = frontier // 4
    pair = frontier == 8
    return f"""        const int full_groups = (block_count - 1) >> 2;
        const int tail_count = block_count - (full_groups << 2);
        for (int phase = 0; phase < 5; ++phase) {{
            bool active = false;
            bool quad = false;
            bool pair = false;
            bool strided = false;
            int block_base = 0;
            if (diamond_first) {{
                if (phase == 0) {{
                    active = true;
                    pair = {str(pair).lower()};
                    strided = pair;
                    block_base = rank;
                }} else if ((phase == 1 || phase == 2) && rank > 0) {{
                    const int group = {group_start} + (phase - 1) * 3 + (rank - 1);
                    active = group < full_groups;
                    quad = active;
                    block_base = group << 2;
                }} else if (phase == 3 && rank > 0) {{
                    const int item = rank - 1;
                    active = item < min(tail_count, 3);
                    block_base = (full_groups << 2) + item;
                }} else if (phase == 4 && rank == 1 && tail_count == 4) {{
                    active = true;
                    block_base = (full_groups << 2) + 3;
                }}
            }} else {{
                int production_wave = rank;
                #pragma unroll
                for (int prior = 0; prior < phase; ++prior) {{
                    if (production_wave < block_count)
                        production_wave +=
                            production_wave + 13 < block_count ? 16 : 4;
                }}
                active = production_wave < block_count;
                quad = active && production_wave + 13 < block_count;
                strided = quad;
                block_base = production_wave;
            }}
            if (!active) continue;
            const int subgroup = quad ? (warp >> 3) : (pair ? (warp >> 4) : 0);
            const int local_warp = quad ? (warp & 7) : (pair ? (warp & 15) : warp);
            const int local_warps = quad ? 8 : (pair ? 16 : warps);
            const int tile_copies = quad ? 4 : (pair ? 2 : 1);
            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);"""


def candidate_source(frontier):
    source, old_name = production_source()
    name = f"e1068_b32_continuous_frontier{frontier}"
    source = source.replace(old_name, name, 1)
    old = schedule_anchor()
    if source.count(old) != 1:
        raise RuntimeError("continuous schedule anchor changed")
    source = source.replace(old, candidate_schedule(frontier), 1)
    copies = "(quad ? 4 : 1)"
    if source.count(copies) != 2:
        raise RuntimeError(f"expected two tile-copy loops, got {source.count(copies)}")
    source = source.replace(copies, "tile_copies")
    return source, name


@functools.cache
def kernel(frontier):
    source, name = candidate_source(frontier)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def chase(matrix, frontier):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel(frontier).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(frontier):
    if frontier is None:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL
    else:
        sub._e549_band32_to_tridiagonal_n1024 = (
            lambda matrix: chase(matrix, frontier)
        )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


@torch.no_grad()
def parent(matrix, frontier):
    with patched(frontier):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    screens = {}
    for frontier in (4, 8):
        candidate = chase(band, frontier)
        equality = {
            "matrix": bool(torch.equal(reference[0], candidate[0])),
            "reflectors": bool(torch.equal(reference[1], candidate[1])),
            "matrix_max_abs": float((reference[0] - candidate[0]).abs().amax()),
            "reflectors_max_abs": float(
                (reference[1] - candidate[1]).abs().amax()
            ),
        }
        timing = None
        if equality["matrix"] and equality["reflectors"]:
            timing = harness.paired(
                lambda: ORIGINAL(band),
                lambda frontier=frontier: chase(band, frontier),
                24,
            )
        screens[str(frontier)] = {"equality": equality, "stage": timing}
        print(frontier, screens[str(frontier)], flush=True)
    valid = [
        frontier for frontier in (4, 8)
        if screens[str(frontier)]["stage"] is not None
    ]
    best = max(
        valid,
        key=lambda frontier: screens[str(frontier)]["stage"][
            "paired_saving_median_ms"
        ],
        default=None,
    )
    parent_checker = None
    parent_timing = None
    if best is not None and screens[str(best)]["stage"]["paired_saving_median_ms"] >= 0.15:
        output = parent(matrix, best)
        parent_checker = list(check_implementation(matrix, output)); del output
        if parent_checker[0]:
            parent_timing = harness.paired(
                lambda: parent(matrix, None),
                lambda: parent(matrix, best),
                20,
            )
    result = {
        "experiment": "E1068 B32 continuous-diamond release frontier",
        "submission_sha256": EXPECTED,
        "screens": screens,
        "best_frontier": best,
        "parent_checker": parent_checker,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
