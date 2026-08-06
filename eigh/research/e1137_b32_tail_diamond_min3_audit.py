"""E1137: full parent/rotation audit for E1136's min-3 tail diamond."""

from __future__ import annotations

from contextlib import contextmanager
import json

import torch

import submission as sub
from reference import check_implementation
from research import e1135_b32_tail_diamond as base
from research import e1136_b32_tail_diamond_frontier as frontier
from research import e929_mixed1024_wavefront_b32 as route


OUTPUT = base.ROOT / "results/e1137_b32_tail_diamond_min3_audit.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024
MINIMUM = 3


@torch.no_grad()
def chase(matrix):
    return frontier.chase(matrix, MINIMUM)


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
    if base.digest() != base.EXPECTED:
        raise RuntimeError(f"source drift: {base.digest()}")
    matrix = base.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    candidate = chase(band)
    equality = {
        "matrix": bool(torch.equal(reference[0], candidate[0])),
        "reflectors": bool(torch.equal(reference[1], candidate[1])),
        "matrix_max_abs": float((reference[0] - candidate[0]).abs().amax()),
        "reflectors_max_abs": float(
            (reference[1] - candidate[1]).abs().amax()
        ),
    }
    checker = list(check_implementation(matrix, parent(matrix, True)))
    stage = base.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    parent_timing = base.paired(
        lambda: parent(matrix, False), lambda: parent(matrix, True), 24
    )
    rotations = []
    if (
        equality["matrix"]
        and checker[0]
        and stage["paired_saving_median_ms"] >= 0.10
        and parent_timing["paired_saving_median_ms"] >= 0.05
    ):
        for rotation in base.ROTATIONS:
            rotated = base.matrix_for(rotation)
            stage_reference = ORIGINAL(route.common_band(rotated))
            stage_candidate = chase(route.common_band(rotated))
            output = parent(rotated, True)
            rotations.append({
                "rotation": rotation,
                "matrix_bitwise": bool(
                    torch.equal(stage_reference[0], stage_candidate[0])
                ),
                "reflectors_bitwise": bool(
                    torch.equal(stage_reference[1], stage_candidate[1])
                ),
                "checker": list(check_implementation(rotated, output)),
            })
            del rotated, stage_reference, stage_candidate, output
    promote = (
        len(rotations) == len(base.ROTATIONS)
        and all(row["matrix_bitwise"] and row["checker"][0] for row in rotations)
        and stage["paired_saving_median_ms"] >= 0.10
        and parent_timing["paired_saving_median_ms"] >= 0.05
    )
    result = {
        "experiment": "E1137 B32 min-3 tail diamond audit",
        "submission_sha256": base.EXPECTED,
        "equality": equality,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": "PROMOTE" if promote else "NO_GO",
        "submission_sha256_at_finish": base.digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
