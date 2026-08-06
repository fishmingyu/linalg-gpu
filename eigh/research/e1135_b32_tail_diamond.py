"""E1135: extend the production B32 diamond into the 9--16 block tail.

The E1073 production schedule overlaps adjacent output columns only while the
previous column has at least 17 spatial blocks.  For columns 510--765 the
same dependency proof still applies, but three consumer CTAs are sufficient:
rank 0 constructs the next reflector chain while ranks 1--3 update contiguous
four-block groups.  A second phase handles the final quad or 1--3 singleton
blocks.  The arithmetic and publication fences are byte-for-byte inherited
from production; only ownership in the previously non-overlapped tail changes.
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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e929_mixed1024_wavefront_b32 as route
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "802cecc16ab1423bc4a6e106ce0e760c6664712ade4974b5f4cc0229056eb237"
OUTPUT = ROOT / "results/e1135_b32_tail_diamond.json"
NAME = "e1135_band32_n1024_cluster4_head_and_tail_diamond"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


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
    raise RuntimeError("production source capture did not intercept compilation")


def candidate_schedule():
    return r'''        const int full_groups = (block_count - 1) >> 2;
        const int tail_count = block_count - (full_groups << 2);
        const int consumer_groups = full_groups - 2;
        const bool tail_diamond_first =
            diamond_first && block_count < 17;
        for (int phase = 0; phase < 6; ++phase) {
            bool active = false;
            bool quad = false;
            bool pair = false;
            bool strided = false;
            int block_base = 0;
            if (tail_diamond_first) {
                // Rank 0 is a pure next-column producer.  A quad may not
                // contain the final spatial block: the final block lacks a
                // neighboring cross tile, so that branch would diverge
                // around CTA barriers.  Cover only groups before the final
                // block as quads and schedule the 1--4 tail blocks singly.
                const int interior_quads = (block_count - 1) >> 2;
                const int scalar_tail =
                    block_count - (interior_quads << 2);
                if (rank > 0 && phase == 0) {
                    const int group = rank - 1;
                    active = group < interior_quads;
                    quad = active;
                    block_base = group << 2;
                } else if (rank > 0 && phase == 1) {
                    const int item = rank - 1;
                    active = item < scalar_tail;
                    block_base = (interior_quads << 2) + item;
                } else if (rank == 1 && phase == 2) {
                    active = scalar_tail == 4;
                    block_base = (interior_quads << 2) + 3;
                }
            } else if (diamond_first) {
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
            const int subgroup =
                quad ? (warp >> 3) : (pair ? (warp >> 4) : 0);
            const int local_warp =
                quad ? (warp & 7) : (pair ? (warp & 15) : warp);
            const int local_warps = quad ? 8 : (pair ? 16 : warps);
            const int tile_copies = quad ? 4 : (pair ? 2 : 1);
            const int block = strided
                ? block_base + subgroup * 4
                : (quad ? block_base + subgroup : block_base);'''


def candidate_source():
    source, old_name = production_source()
    source = source.replace(old_name, NAME, 1)
    old_conditions = r'''        const bool diamond_first =
            output_column < 511
            && output_column + 1 < n - 2
            && block_count >= 17;
        const int previous_blocks =
            (n - (output_column - 1) - 2 + bandwidth - 1) / bandwidth;
        const bool diamond_second =
            output_column > 0
            && output_column < 512
            && previous_blocks >= 17;'''
    new_conditions = r'''        const bool diamond_first =
            output_column < 766
            && output_column + 1 < n - 2
            && block_count >= 9;
        const int previous_blocks =
            (n - (output_column - 1) - 2 + bandwidth - 1) / bandwidth;
        const bool diamond_second =
            output_column > 0
            && output_column < 767
            && previous_blocks >= 9;'''
    if source.count(old_conditions) != 1:
        raise RuntimeError("production diamond condition anchor changed")
    source = source.replace(old_conditions, new_conditions, 1)
    start = source.index("        const int full_groups =")
    end = source.index("            const int support_start", start)
    if "consumer_groups = full_groups - 2" not in source[start:end]:
        raise RuntimeError("production balanced schedule anchor changed")
    return source[:start] + candidate_schedule() + "\n" + source[end:]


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


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "mixed")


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


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(old, new, pairs):
    old(); new(); new(); old(); torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        arms = (("old", old), ("new", new))
        if index & 1:
            arms = tuple(reversed(arms))
        row = {}
        for name, function in arms:
            row[name] = elapsed(function)
        base.append(row["old"])
        trial.append(row["new"])
        savings.append(row["old"] - row["new"])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "base_samples_ms": base,
        "candidate_samples_ms": trial,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")
    matrix = matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    candidate = chase(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], candidate[0])),
        "reflectors": bool(torch.equal(reference[1], candidate[1])),
        "matrix_max_abs": float((reference[0] - candidate[0]).abs().amax()),
        "reflectors_max_abs": float((reference[1] - candidate[1]).abs().amax()),
    }
    checker = list(check_implementation(matrix, parent(matrix, True)))
    stage = None
    parent_timing = None
    rotations = []
    decision = "CORRECTNESS_GATE"
    if checker[0] and equality["matrix"]:
        stage = paired(lambda: ORIGINAL(band), lambda: chase(band), 16)
        if stage["paired_saving_median_ms"] >= 0.10:
            parent_timing = paired(
                lambda: parent(matrix, False), lambda: parent(matrix, True), 16
            )
            if parent_timing["paired_saving_median_ms"] >= 0.05:
                for rotation in ROTATIONS:
                    rotated = matrix_for(rotation)
                    result = parent(rotated, True)
                    rotations.append({
                        "rotation": rotation,
                        "checker": list(check_implementation(rotated, result)),
                    })
                    del result, rotated
                decision = (
                    "PROMOTE"
                    if all(row["checker"][0] for row in rotations)
                    else "ROTATION_GATE"
                )
            else:
                decision = "NO_GO_PARENT"
        else:
            decision = "NO_GO_STAGE"
    result = {
        "experiment": "E1135 B32 9--16 block tail diamond",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": decision,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
