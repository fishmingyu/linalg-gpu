"""E1060: use cluster-scope fences for the continuous B32 diamond."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research import e1057_b32_publish_barrier as assets
from research import e929_mixed1024_wavefront_b32 as route


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e216664bd27f3109e14bbc0d2aec2879be2702a13054fcb4ec5cefb781e93a9"
OUTPUT = ROOT / "results/e1060_b32_cluster_fence.json"
NAME = "e1060_b32_continuous_diamond_cluster_fence"
ORIGINAL = sub._e549_band32_to_tridiagonal_n1024


def source_hash():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source():
    source, old_name = assets.production_source()
    source = source.replace(old_name, NAME, 1)
    old = "                    __threadfence();"
    new = '                    asm volatile("fence.acq_rel.cluster;" ::: "memory");'
    if source.count(old) != 1:
        raise RuntimeError("tail cluster-fence anchor changed")
    source = source.replace(old, new, 1)
    old = "                __threadfence();"
    new = '                asm volatile("fence.acq_rel.cluster;" ::: "memory");'
    if source.count(old) != 1:
        raise RuntimeError("cross cluster-fence anchor changed")
    return source.replace(old, new, 1)


@sub.memo(maxsize=1)
def kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 32, 64), device=matrix.device
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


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


@torch.no_grad()
def main():
    digest = source_hash()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    if torch.cuda.current_stream() != torch.cuda.default_stream():
        raise RuntimeError("default CUDA queue required")
    matrix = assets.matrix_for()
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
    stage = None
    parent_timing = None
    rotations = []
    if checker[0] and equality["matrix"] and equality["reflectors"]:
        stage = assets.paired(lambda: ORIGINAL(band), lambda: chase(band), 24)
        if stage["paired_saving_median_ms"] >= 0.08:
            parent_timing = assets.paired(
                lambda: parent(matrix, False), lambda: parent(matrix, True), 20
            )
        if parent_timing is not None and parent_timing["paired_saving_median_ms"] >= 0.05:
            for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
                rotated = assets.matrix_for(rotation)
                result = parent(rotated, True)
                rotations.append({
                    "rotation": rotation,
                    "checker": list(check_implementation(rotated, result)),
                })
                del rotated, result
    promote = (
        len(rotations) == 8
        and all(row["checker"][0] for row in rotations)
        and stage is not None
        and stage["paired_saving_median_ms"] >= 0.08
    )
    result = {
        "experiment": "E1060 B32 cluster-scope publication fence",
        "submission_sha256": digest,
        "equality": equality,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "rotations": rotations,
        "decision": "PROMOTE" if promote else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
