"""E1231: measure the true cost/necessity of n160 adjacent MGS.

This is an ablation, not a promotion shortcut.  It reuses E1230's bitwise
twisted-inverse formulation but removes both local and cross-rank MGS.  A
failure decides whether a separate compact MGS kernel is worth engineering.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired
from research import e1230_n160_recompute_left_residency as base


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = base.EXPECTED
OUTPUT = ROOT / "results/e1231_n160_mgs_ablation.json"
NAME = "e1231_solve160_no_adjacent_mgs"
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 123, 1729)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source():
    text = base.candidate_source().replace(base.NAME, NAME)
    begin = text.index("  // Adjacent close pairs form a path.")
    marker = "  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();"
    end = text.index(marker, begin) + len(marker)
    return text[:begin] + """  // E1231 ablation: external parent Newton receives raw inverse vectors.
  cluster.sync();
  if (rank == 0 && tid == 0) timers[matrix_id * 5 + 2] = clock64();""" + text[end:]


@lru_cache(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source(), NAME), NAME)


@torch.no_grad()
def leaf(data):
    batch = data.shape[0]
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.zeros((batch, 5), device=data.device, dtype=torch.int64)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    sub._e1008_reduce160_block2_kernel().launch(
        (batch, 1, 1), (320, 1, 1),
        (data, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E1008_REDUCE160_BLOCK2_SHARED,
    )
    kernel().launch_pdl(
        (batch * 2, 1, 1), (256, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=base.SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


def matrix(rotation=None):
    declared = 1029 if rotation is None else _combine(1029, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def capture(data):
    holder = []
    original = sub._e107_eigh160

    def wrapped(value):
        holder.append(value.detach().clone())
        return original(value)

    sub._e107_eigh160 = wrapped
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e107_eigh160 = original
    if len(holder) != 1:
        raise RuntimeError(len(holder))
    return holder[0]


@torch.no_grad()
def run(data, enabled):
    original = sub._e107_eigh160
    sub._e107_eigh160 = leaf if enabled else original
    try:
        return sub.custom_kernel(data)
    finally:
        sub._e107_eigh160 = original


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = matrix()
    leaves = capture(data)
    stage = paired(lambda: sub._e107_eigh160(leaves), lambda: leaf(leaves), 32)
    output = run(data, True)
    checker = list(check_implementation(data, output))
    del output
    parent = None
    rotations = []
    if checker[0] and stage["paired_saving_median_ms"] >= 0.20:
        parent = paired(lambda: run(data, False), lambda: run(data, True), 32)
        if parent["paired_saving_median_ms"] >= 0.15:
            for rotation in ROTATIONS:
                local = matrix(rotation)
                result = run(local, True)
                check = list(check_implementation(local, result))
                rotations.append({"rotation": rotation, "checker": check})
                if not check[0]:
                    break
    result = {
        "experiment": "E1231 n160 adjacent MGS ablation",
        "submission_sha256": EXPECTED,
        "stage_timing": stage,
        "checker": checker,
        "parent_timing": parent,
        "rotations": rotations,
        "decision": (
            "MGS_SEPARATE_KERNEL_WORTHWHILE"
            if stage["paired_saving_median_ms"] >= 0.20 and not checker[0]
            else "NO_GO_ABLATION"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
