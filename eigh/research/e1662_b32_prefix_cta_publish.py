"""E1662: replace E1661's v0 atomic/poll with the existing CTA rendezvous."""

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
from research.e1661_b32_prefix_producer_overlap import difference
from utils import clear_l2_cache


EXPECTED = "1bb186971f687985f545e0078694831070be9fbb4cd6937d7cbcf45d0d2c23e0"
OUTPUT = ROOT / "results/e1662_b32_prefix_cta_publish.json"
MAIN_NAME = "e1662_b32_lower_main_prefix_cta_publish"
TAIL_NAME = "e1662_b32_tail_prefix_cta_publish"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
ROTATIONS = (17, 5907, 99173, 20260703)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source(source, old_name, new_name):
    source = source.replace(old_name, new_name, 1)
    for old in (
        "    __shared__ volatile int prefix_ready;\n",
        "    if (tid == 0) prefix_ready = 0;\n",
    ):
        if source.count(old) != 1:
            raise RuntimeError(f"prefix readiness anchor changed: {old!r}")
        source = source.replace(old, "", 1)
    publish = r'''            if (rank == 0 && lane == 0) {
                __threadfence_block();
                atomicExch((int*)&prefix_ready, epoch + 1);
            }
'''
    wait = r'''            if (lane == 0) {
                while (atomicAdd((int*)&prefix_ready, 0) < epoch + 1)
                    __nanosleep(64);
            }
            __syncwarp();
'''
    if source.count(publish) != 2 or source.count(wait) != 2:
        raise RuntimeError("prefix atomic protocol changed")
    source = source.replace(publish, "").replace(wait, "")

    marker = "        // Generate v_0 directly from the target band column.\n"
    chain = "        // The first column of H_k is all that is needed to create the next\n"
    barrier = '        if (warp < 16) asm volatile("bar.sync 1, 512;" ::: "memory");\n'
    prefix_marker = "        // Prefix update overlaps the downstream reflector producer.\n"
    cursor = 0
    for _ in range(2):
        begin = source.find(marker, cursor)
        end = source.find(chain, begin)
        if begin < 0 or end < 0:
            raise RuntimeError("v0 section changed")
        section = source[begin:end]
        prefix_begin = section.index(prefix_marker)
        barrier_begin = section.index(barrier, prefix_begin)
        prefix = section[prefix_begin:barrier_begin]
        section = (
            section[:prefix_begin]
            + "        __syncthreads();\n"
            + prefix
            + section[barrier_begin + len(barrier):]
        )
        source = source[:begin] + section + source[end:]
        cursor = begin + len(section) + len(chain)
    return source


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
def chase(matrix, candidate):
    output = matrix
    reflectors = storage(matrix)
    (main_kernel() if candidate else sub._e1208_b32_main_kernel()).launch(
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
    (tail_kernel() if candidate else sub._e1208_b32_tail_kernel()).launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(candidate):
    if candidate:
        sub._e549_band32_to_tridiagonal_n1024 = lambda matrix: chase(matrix, True)
    else:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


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


def paired(production, candidate, pairs=24):
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (
            (("production", production), ("candidate", candidate))
            if pair % 2 == 0
            else (("candidate", candidate), ("production", production))
        )
        local = {}
        for name, function in order:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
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
    reference = chase(band.clone(), False)
    trial = chase(band.clone(), True)
    torch.cuda.synchronize()
    equality = difference(reference, trial)
    stage = None
    checker = None
    parent_ab = None
    rotations = []
    if equality["matrix_bitwise"] and equality["reflectors_bitwise"]:
        stage = paired(
            lambda: chase(band.clone(), False),
            lambda: chase(band.clone(), True),
        )
        if stage["paired_saving_median_ms"] >= 0.04:
            data = matrix_for()
            output = parent(data, True)
            checker = list(check_implementation(data, output))
            if checker[0]:
                parent_ab = paired(
                    lambda: parent(data, False),
                    lambda: parent(data, True),
                )
                for rotation in ROTATIONS:
                    rotated = matrix_for(rotation)
                    rotated_output = parent(rotated, True)
                    rotations.append(
                        {
                            "rotation": rotation,
                            "checker": list(
                                check_implementation(rotated, rotated_output)
                            ),
                        }
                    )
    result = {
        "experiment": "E1662 B32 prefix CTA publication",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "equality": equality,
        "stage_ab": stage,
        "parent_checker": checker,
        "parent_ab": parent_ab,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.04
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
