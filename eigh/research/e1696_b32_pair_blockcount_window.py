"""E1696: isolate the profitable B32 pair-consumer block-count window.

E1695's cumulative thresholds imply that block counts 6, 7, and 8 each favor
two 16-warp updates per CTA, while block count 5 and counts >=9 favor four
eight-warp updates.  Test exact windows and promote only from complete-parent
timing plus seed rotations.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e1670_b32_reader_scoped_acquire as base
from research.e1661_b32_prefix_producer_overlap import difference
from research import e1695_b32_late_pair_hybrid as threshold_asset


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1696_b32_pair_blockcount_window.json"
WINDOWS = {
    "only8": "block_count == 8",
    "seven_eight": "block_count >= 7 && block_count <= 8",
    "six_eight": "block_count >= 6 && block_count <= 8",
    "six_seven": "block_count >= 6 && block_count <= 7",
}
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
ROTATIONS = (17, 5907, 99173, 20260703, 3, 42, 1234, 31337)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source(label: str):
    old_name, source = threshold_asset.candidate_source(8)
    name = f"e1696_b32_pair_{label}"
    source = source.replace(old_name, name, 1)
    anchor = "rank > 0 && block_count <= 8"
    replacement = f"rank > 0 && ({WINDOWS[label]})"
    if source.count(anchor) != 1:
        raise RuntimeError(f"E1696 condition anchor: {source.count(anchor)}")
    return name, source.replace(anchor, replacement, 1)


@functools.cache
def kernel(label: str):
    name, source = candidate_source(label)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


def storage(matrix):
    return torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device,
        dtype=torch.float32,
    )


@torch.no_grad()
def chase(matrix, label=None):
    reflectors = storage(matrix)
    (sub._e1208_b32_main_kernel() if label is None else kernel(label)).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (matrix, reflectors)
    )
    tiles = (1024 - sub._E1208_B32_BOUNDARY + 31) // 32
    sub._e1208_b32_mirror_kernel().launch(
        (matrix.shape[0], tiles, tiles), (32, 8, 1),
        (matrix, matrix.shape[0]),
    )
    sub._e1208_b32_tail_kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (matrix, reflectors)
    )
    return matrix, reflectors


@contextmanager
def patched(label):
    sub._e549_band32_to_tridiagonal_n1024 = (
        ORIGINAL if label is None else lambda matrix: chase(matrix, label)
    )
    try:
        yield
    finally:
        sub._e549_band32_to_tridiagonal_n1024 = ORIGINAL


def parent(data, label):
    with patched(label):
        return sub.custom_kernel(data)


def matrix_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    band = base.assets.common_band()
    reference = chase(band.clone())
    rows = []
    for label in WINDOWS:
        trial = chase(band.clone(), label)
        torch.cuda.synchronize()
        equality = difference(reference, trial)
        timing = None
        if equality["matrix_bitwise"] and equality["reflectors_bitwise"]:
            timing = base.paired(
                lambda: chase(band.clone()),
                lambda label=label: chase(band.clone(), label),
                pairs=24,
            )
        row = {"label": label, "equality": equality, "stage_ab": timing}
        rows.append(row)
        print(json.dumps(row), flush=True)

    passing = [
        row for row in rows
        if row["stage_ab"] is not None
        and row["stage_ab"]["paired_saving_median_ms"] >= 0.08
    ]
    selected = max(
        passing,
        key=lambda row: row["stage_ab"]["paired_saving_median_ms"],
        default=None,
    )
    parent_checker = parent_ab = None
    rotations = []
    if selected is not None:
        label = selected["label"]
        data = matrix_for()
        output = parent(data, label)
        parent_checker = list(check_implementation(data, output))
        if parent_checker[0]:
            parent_ab = base.paired(
                lambda: parent(data, None),
                lambda: parent(data, label),
                pairs=24,
            )
        if (
            parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.06
        ):
            for rotation in ROTATIONS:
                rotated = matrix_for(rotation)
                rotations.append({
                    "rotation": rotation,
                    "checker": list(check_implementation(
                        rotated, parent(rotated, label)
                    )),
                })
                print(json.dumps(rotations[-1]), flush=True)
    result = {
        "experiment": "E1696 B32 pair block-count window",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "rows": rows,
        "selected": None if selected is None else selected["label"],
        "parent_checker": parent_checker,
        "parent_ab": parent_ab,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if selected is not None
            and parent_ab is not None
            and parent_ab["paired_saving_median_ms"] >= 0.06
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
