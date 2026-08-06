"""E1136: sweep the minimum block count for E1135's tail diamond."""

from __future__ import annotations

import functools
import json
from pathlib import Path

import torch

import submission as sub
from research import e1135_b32_tail_diamond as base
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1136_b32_tail_diamond_frontier.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source_for(minimum_blocks: int):
    source = base.candidate_source()
    name = f"e1136_b32_tail_diamond_min{minimum_blocks}"
    source = source.replace(base.NAME, name, 1)
    source = source.replace(
        "output_column < 766", "output_column < 1021", 1
    ).replace(
        "output_column < 767", "output_column < 1022", 1
    ).replace(
        "block_count >= 9", f"block_count >= {minimum_blocks}", 1
    ).replace(
        "previous_blocks >= 9", f"previous_blocks >= {minimum_blocks}", 1
    )
    return source, name


@functools.cache
def kernel(minimum_blocks: int):
    source, name = source_for(minimum_blocks)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def chase(matrix, minimum_blocks: int):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 1024, 32, 64), device=matrix.device)
    kernel(minimum_blocks).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@torch.no_grad()
def main():
    if base.digest() != base.EXPECTED:
        raise RuntimeError(f"source drift: {base.digest()}")
    matrix = base.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    screens = {}
    for minimum in (9, 8, 7, 6, 5, 4, 3, 2):
        candidate = chase(band, minimum)
        equality = {
            "matrix": bool(torch.equal(reference[0], candidate[0])),
            "reflectors": bool(torch.equal(reference[1], candidate[1])),
            "matrix_max_abs": float((reference[0] - candidate[0]).abs().amax()),
            "reflectors_max_abs": float(
                (reference[1] - candidate[1]).abs().amax()
            ),
        }
        timing = None
        if equality["matrix"]:
            timing = base.paired(
                lambda: ORIGINAL(band),
                lambda minimum=minimum: chase(band, minimum),
                8,
            )
        screens[str(minimum)] = {"equality": equality, "stage_timing": timing}
        print(minimum, screens[str(minimum)], flush=True)
    valid = [
        minimum for minimum in (9, 8, 7, 6, 5, 4, 3, 2)
        if screens[str(minimum)]["stage_timing"] is not None
    ]
    best = max(
        valid,
        key=lambda minimum: screens[str(minimum)]["stage_timing"][
            "paired_saving_median_ms"
        ],
    )
    result = {
        "experiment": "E1136 B32 tail diamond minimum-block frontier",
        "submission_sha256": base.EXPECTED,
        "screens": screens,
        "best_minimum_blocks": best,
        "submission_sha256_at_finish": base.digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
