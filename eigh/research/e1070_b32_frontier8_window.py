"""E1070: rescan the continuous-diamond window after frontier balancing."""

from __future__ import annotations

import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from research import e1057_b32_publish_barrier as harness
from research import e1069_b32_frontier8_balanced as base
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = base.EXPECTED
OUTPUT = ROOT / "results/e1070_b32_frontier8_window.json"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def source_for(end):
    source = base.candidate_source()
    name = f"e1070_b32_frontier8_balanced_end{end}"
    source = source.replace(base.NAME, name, 1)
    first = "output_column < 383"
    second = "output_column < 384"
    if source.count(first) != 1 or source.count(second) != 1:
        raise RuntimeError("diamond-window anchors changed")
    source = source.replace(first, f"output_column < {end - 1}", 1)
    source = source.replace(second, f"output_column < {end}", 1)
    return source, name


@functools.cache
def kernel(end):
    source, name = source_for(end)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def chase(matrix, end):
    output = matrix.clone()
    reflectors = torch.empty((matrix.shape[0], 1024, 32, 64), device=matrix.device)
    kernel(end).launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    matrix = harness.matrix_for()
    band = route.common_band(matrix)
    reference = ORIGINAL(band)
    screens = {}
    for end in (320, 384, 448, 512):
        candidate = chase(band, end)
        equality = {
            "matrix": bool(torch.equal(reference[0], candidate[0])),
            "reflectors": bool(torch.equal(reference[1], candidate[1])),
        }
        timing = None
        if equality["matrix"] and equality["reflectors"]:
            timing = harness.paired(
                lambda: ORIGINAL(band),
                lambda end=end: chase(band, end),
                12,
            )
        screens[str(end)] = {"equality": equality, "stage": timing}
        print(end, screens[str(end)], flush=True)
    best = max(
        (320, 384, 448, 512),
        key=lambda end: screens[str(end)]["stage"]["paired_saving_median_ms"],
    )
    result = {
        "experiment": "E1070 balanced frontier-8 B32 window sweep",
        "submission_sha256": EXPECTED,
        "screens": screens,
        "best_end": best,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
