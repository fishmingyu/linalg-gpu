"""E1062: incremental end-window screen for E1059 continuous B32."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import torch

import submission as sub
from research import e1057_b32_publish_barrier as assets
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e216664bd27f3109e14bbc0d2aec2879be2702a13054fcb4ec5cefb781e93a9"
END = int(os.environ.get("E1062_END", "512"))
NAME = f"e1062_b32_continuous_end{END}"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def candidate_source():
    source, old_name = assets.production_source()
    source = source.replace(old_name, NAME, 1)
    old_first = "output_column < 383"
    old_second = "output_column < 384"
    if source.count(old_first) != 1 or source.count(old_second) != 1:
        raise RuntimeError("continuous window anchors changed")
    source = source.replace(old_first, f"output_column < {END - 1}", 1)
    return source.replace(old_second, f"output_column < {END}", 1)


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1), (1024, 1, 1), (output, reflectors)
    )
    return output, reflectors


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    matrix = assets.matrix_for()
    band = route.common_band(matrix)
    old = ORIGINAL(band)
    new = chase(band)
    equality = {
        "matrix": bool(torch.equal(old[0], new[0])),
        "reflectors": bool(torch.equal(old[1], new[1])),
    }
    timing = assets.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
    result = {
        "experiment": "E1062 continuous B32 end-window",
        "submission_sha256": digest,
        "candidate_end": END,
        "equality": equality,
        "timing": timing,
        "decision": (
            "PROMOTE_END" if all(equality.values())
            and timing["paired_saving_median_ms"] >= 0.03 else "KEEP_384"
        ),
    }
    path = ROOT / f"results/e1062_b32_continuous_end{END}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
