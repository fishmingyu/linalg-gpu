"""E1661: overlap B32 prefix update with the reflector producer.

The prefix update depends only on v0.  Production delays it until the entire
spatial reflector chain is complete.  The candidate publishes v0 to rank0
warp16, which performs the unchanged prefix dot/store while warps0--15 keep
constructing downstream reflectors.  The existing column-end cluster
rendezvous remains the completion fence.  Research only.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1659_b32_main_dependency_clock as assets
from utils import clear_l2_cache


EXPECTED = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
OUTPUT = ROOT / "results/e1661_b32_prefix_producer_overlap.json"
MAIN_NAME = "e1661_b32_lower_main_prefix_overlap"
TAIL_NAME = "e1661_b32_tail_prefix_overlap"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
ROTATIONS = (17, 5907, 99173, 20260703)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def transform_v0_segment(segment, prefix):
    publish_anchor = '''            chain_h[i0] = (i0 == 0 ? 1.0f : 0.0f)
                - 2.0f * x0 * h_v0;'''
    publish = publish_anchor + r'''
            if (rank == 0 && lane == 0) {
                __threadfence_block();
                atomicExch((int*)&prefix_ready, epoch + 1);
            }'''
    if segment.count(publish_anchor) != 1:
        raise RuntimeError("v0 publication anchor changed")
    segment = segment.replace(publish_anchor, publish, 1)
    barrier = '        if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");\n'
    if segment.count(barrier) != 1:
        raise RuntimeError("first producer barrier changed")
    return segment.replace(barrier, prefix + barrier, 1)


def candidate_source(source, old_name, new_name):
    source = source.replace(old_name, new_name, 1)
    prefix_begin = source.index(
        "        // Only rank 0 owns the prefix row/column.\n"
    )
    prefix_end_marker = "        const int full_groups = (block_count - 1) >> 2;"
    prefix_end = source.index(prefix_end_marker, prefix_begin)
    original_prefix = source[prefix_begin:prefix_end]
    if original_prefix.count("if (rank == 0 && warp == 0) {") != 1:
        raise RuntimeError("prefix owner changed")
    prefix = original_prefix.replace(
        "        // Only rank 0 owns the prefix row/column.\n",
        "        // Prefix update overlaps the downstream reflector producer.\n",
        1,
    ).replace(
        "        if (rank == 0 && warp == 0) {",
        '''        if (rank == 0 && warp == 16) {
            if (lane == 0) {
                while (atomicAdd((int*)&prefix_ready, 0) < epoch + 1)
                    __nanosleep(64);
            }
            __syncwarp();''',
        1,
    )
    trailing_barrier = "        __syncthreads();\n\n"
    if not prefix.endswith(trailing_barrier):
        raise RuntimeError("prefix trailing barrier changed")
    prefix = prefix[: -len(trailing_barrier)]

    ready = '''    __shared__ volatile int ready[32];
    volatile int* ready0'''
    ready_new = '''    __shared__ volatile int ready[32];
    __shared__ volatile int prefix_ready;
    volatile int* ready0'''
    if source.count(ready) != 1:
        raise RuntimeError("ready declaration changed")
    source = source.replace(ready, ready_new, 1)
    initialize = '''    if (tid < 32) ready[tid] = 0;
    cluster.sync();'''
    initialize_new = '''    if (tid < 32) ready[tid] = 0;
    if (tid == 0) prefix_ready = 0;
    cluster.sync();'''
    if source.count(initialize) != 1:
        raise RuntimeError("ready initialization changed")
    source = source.replace(initialize, initialize_new, 1)

    marker = "        // Generate v_0 directly from the target band column.\n"
    chain = "        // The first column of H_k is all that is needed to create the next\n"
    cursor = 0
    for _ in range(2):
        begin = source.find(marker, cursor)
        end = source.find(chain, begin)
        if begin < 0 or end < 0:
            raise RuntimeError("v0 producer section changed")
        section = transform_v0_segment(source[begin:end], prefix)
        source = source[:begin] + section + source[end:]
        cursor = begin + len(section) + len(chain)
    if source.find(marker, cursor) >= 0:
        raise RuntimeError("unexpected third v0 producer section")

    prefix_begin = source.index(
        "        // Only rank 0 owns the prefix row/column.\n"
    )
    prefix_end = source.index(prefix_end_marker, prefix_begin)
    replacement = (
        "        // Prefix update completed concurrently in rank0 warp16.\n"
    )
    return source[:prefix_begin] + replacement + source[prefix_end:]


@functools.cache
def main_kernel():
    source = candidate_source(
        sub._e1208_b32_main_source(), sub._E1208_B32_MAIN_NAME, MAIN_NAME
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, MAIN_NAME), MAIN_NAME)


@functools.cache
def tail_kernel():
    source = candidate_source(
        sub._e1208_b32_tail_source(), sub._E1208_B32_TAIL_NAME, TAIL_NAME
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, TAIL_NAME), TAIL_NAME)


def storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def chase(matrix, main_candidate, tail_candidate):
    output = matrix
    reflectors = storage(matrix)
    (main_kernel() if main_candidate else sub._e1208_b32_main_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles),
        (32, 8, 1),
        (output, matrix.shape[0]),
    )
    (tail_kernel() if tail_candidate else sub._e1208_b32_tail_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(mode):
    if mode is None:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL
    else:
        main_enabled, tail_enabled = mode

        def replacement(matrix):
            return chase(matrix, main_enabled, tail_enabled)

        sub._e549_band32_to_tridiagonal_n1024 = replacement
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def parent(data, mode):
    with patched(mode):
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


def paired(functions, pairs=24):
    for function in functions.values():
        output = function()
        del output
    torch.cuda.synchronize()
    names = tuple(functions)
    samples = {name: [] for name in names}
    for pair in range(pairs):
        order = names if pair % 2 == 0 else tuple(reversed(names))
        for name in order:
            samples[name].append(elapsed(functions[name]))
    medians = {name: statistics.median(values) for name, values in samples.items()}
    return {"pairs": pairs, "medians_ms": medians, "samples_ms": samples}


def difference(reference, candidate):
    column = torch.arange(1024, device=reference[1].device)[:, None]
    block = torch.arange(32, device=reference[1].device)[None, :]
    block_count = torch.div(
        (1022 - column).clamp_min(0) + 31, 32, rounding_mode="floor"
    )
    active = ((column < 1022) & (block < block_count))[None, :, :, None]
    active = active.expand(reference[1].shape[0], -1, -1, 64)
    reference_active = reference[1][active]
    candidate_active = candidate[1][active]
    return {
        "matrix_bitwise": bool(torch.equal(reference[0], candidate[0])),
        "reflectors_bitwise": bool(
            torch.equal(reference_active, candidate_active)
        ),
        "matrix_max_abs": float((reference[0] - candidate[0]).abs().amax()),
        "reflectors_max_abs": float(
            (reference_active - candidate_active).abs().amax()
        ),
    }


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    band = assets.common_band()
    reference = chase(band.clone(), False, False)
    modes = {
        "main_only": (True, False),
        "tail_only": (False, True),
        "both": (True, True),
    }
    equality = {}
    for name, mode in modes.items():
        trial = chase(band.clone(), *mode)
        torch.cuda.synchronize()
        equality[name] = difference(reference, trial)
    all_bitwise = all(
        row["matrix_bitwise"] and row["reflectors_bitwise"]
        for row in equality.values()
    )
    stage = None
    parent_checks = None
    parent_timing = None
    rotations = []
    if all_bitwise:
        stage = paired(
            {
                "production": lambda: chase(band.clone(), False, False),
                "main_only": lambda: chase(band.clone(), True, False),
                "tail_only": lambda: chase(band.clone(), False, True),
                "both": lambda: chase(band.clone(), True, True),
            },
            24,
        )
        saving = stage["medians_ms"]["production"] - stage["medians_ms"]["both"]
        if saving >= 0.10:
            data = matrix_for()
            output = parent(data, (True, True))
            parent_checks = list(check_implementation(data, output))
            if parent_checks[0]:
                parent_timing = paired(
                    {
                        "production": lambda: parent(data, None),
                        "candidate": lambda: parent(data, (True, True)),
                    },
                    24,
                )
                for rotation in ROTATIONS:
                    rotated = matrix_for(rotation)
                    rotated_output = parent(rotated, (True, True))
                    rotations.append(
                        {
                            "rotation": rotation,
                            "checker": list(
                                check_implementation(rotated, rotated_output)
                            ),
                        }
                    )
    stage_saving = (
        stage["medians_ms"]["production"] - stage["medians_ms"]["both"]
        if stage is not None
        else None
    )
    parent_saving = (
        parent_timing["medians_ms"]["production"]
        - parent_timing["medians_ms"]["candidate"]
        if parent_timing is not None
        else None
    )
    result = {
        "experiment": "E1661 B32 prefix/producer overlap",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality": equality,
        "stage_ab": stage,
        "stage_saving_ms": stage_saving,
        "parent_checker": parent_checks,
        "parent_ab": parent_timing,
        "parent_saving_ms": parent_saving,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if stage_saving is not None
            and stage_saving >= 0.10
            and parent_saving is not None
            and parent_saving >= 0.08
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
