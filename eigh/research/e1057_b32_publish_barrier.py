"""E1057: remove the post-publish CTA barrier from E1056's B32 diamond.

Every producer-visible update still executes all-writer ``__threadfence()``,
CTA convergence, and the DSM atomic publication.  The removed barrier is
after that atomic; no local state depends on all four publication warps before
the next phase begins, and the next tile body's existing barriers reconverge
the CTA.  This file never edits submission.py.
"""

from __future__ import annotations

from contextlib import contextmanager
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
EXPECTED = "c445c4759836d35e4d3d8b00515e02557cace0b4eb522f59ad018fbb0f682311"
OUTPUT = ROOT / "results/e1057_b32_publish_barrier.json"
NAME = "e1057_b32_diamond_no_post_publish_barrier"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


class Captured(Exception):
    pass


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def production_source():
    compile_original = sub._fast_nvrtc_compile

    def capture(source, name):
        raise Captured(source, name)

    sub._fast_nvrtc_compile = capture
    try:
        sub._e549_band32_n1024_cluster4_kernel.__wrapped__()
    except Captured as result:
        source, name = result.args
    finally:
        sub._fast_nvrtc_compile = compile_original
    return source, name


def candidate_source():
    source, old_name = production_source()
    source = source.replace(old_name, NAME, 1)
    atomic = "atomicExch((int*)&ready0[block], epoch);"
    removed = 0
    for indent in ("                    ", "                "):
        anchor = atomic + "\n" + indent + "__syncthreads();"
        if source.count(anchor) != 1:
            raise RuntimeError(
                f"post-publish barrier changed at indent {len(indent)}"
            )
        source = source.replace(anchor, atomic, 1)
        removed += 1
    if removed != 2:
        raise RuntimeError(f"expected two removals, got {removed}")
    return source


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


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
    digest = source_hash()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")

    matrix = matrix_for()
    band = route.common_band(matrix)
    old_stage = ORIGINAL(band)
    new_stage = chase(band)
    equality = {
        "matrix": bool(torch.equal(old_stage[0], new_stage[0])),
        "reflectors": bool(torch.equal(old_stage[1], new_stage[1])),
        "matrix_max_abs": float((old_stage[0] - new_stage[0]).abs().amax()),
        "reflectors_max_abs": float((old_stage[1] - new_stage[1]).abs().amax()),
    }
    output = parent(matrix, True)
    checker = list(check_implementation(matrix, output))
    del output
    timing = None
    parent_timing = None
    rotations = []
    if checker[0] and equality["matrix"] and equality["reflectors"]:
        timing = paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
        if timing["paired_saving_median_ms"] >= 0.08:
            parent_timing = paired(
                lambda: parent(matrix, False), lambda: parent(matrix, True), 20
            )
        if parent_timing is not None and parent_timing["paired_saving_median_ms"] >= 0.05:
            for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
                rotated = matrix_for(rotation)
                result = parent(rotated, True)
                rotations.append({
                    "rotation": rotation,
                    "checker": list(check_implementation(rotated, result)),
                })
                del rotated, result
    promote = (
        len(rotations) == 8
        and all(row["checker"][0] for row in rotations)
        and timing is not None
        and timing["paired_saving_median_ms"] >= 0.08
    )
    result = {
        "experiment": "E1057 remove B32 diamond post-publish barrier",
        "submission_sha256": digest,
        "equality": equality,
        "checker": checker,
        "stage_timing": timing,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": "PROMOTE" if promote else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
