"""E1105: use L2-coherent cp.async.cg for cross-rank n512 chain staging."""

from contextlib import contextmanager
import functools
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired
from research.e1102_b32_n512_async_tile_stage import capture_band
import research.e850_mixed512_chain_cpasync as chain


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "352a5a5e9b0d45cae8fa6aee1c1aedf5fb101603b5628e24159f0cd3611df2f7"
OUTPUT = ROOT / "results/e1105_n512_chain_cg.json"
NAME = "e1105_n512_chain_cg"
ORIGINAL_KERNEL = sub._e214_n512_cluster8_kernel


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def candidate_source() -> str:
    source = chain.candidate_source().replace(chain.NAME, NAME)
    instruction = "cp.async.ca.shared.global"
    if source.count(instruction) != 5:
        raise RuntimeError(f"expected five async-copy sites, got {source.count(instruction)}")
    # The chain producer appears before the three diagonal/cross update sites.
    return source.replace(instruction, "cp.async.cg.shared.global", 2)


@functools.cache
def candidate_kernel():
    return sub.CUDAKernel(sub._fast_nvrtc_compile(candidate_source(), NAME), NAME)


@torch.no_grad()
def chase(matrix):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 512, 16, 64), device=matrix.device
    )
    candidate_kernel().launch(
        (matrix.shape[0] * 8, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextmanager
def patched(enabled: bool):
    sub._e214_n512_cluster8_kernel = candidate_kernel if enabled else ORIGINAL_KERNEL
    try:
        yield
    finally:
        sub._e214_n512_cluster8_kernel = ORIGINAL_KERNEL


@torch.no_grad()
def parent(data, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(640, 512, 2, benchmark_input_seed(770001), "mixed")
    band = capture_band(data)
    production = sub._e214_band32_to_tridiagonal_n512(band)
    candidate = chase(band)
    matrix_difference = (production[0] - candidate[0]).abs()
    reflector_difference = (production[1] - candidate[1]).abs()
    equality = {
        "matrix": bool(torch.equal(production[0], candidate[0])),
        "reflectors": bool(torch.equal(production[1], candidate[1])),
        "matrix_max_abs": float(torch.nan_to_num(matrix_difference).amax()),
        "matrix_differences": int((matrix_difference != 0).sum()),
        "reflectors_max_abs": float(torch.nan_to_num(reflector_difference).amax()),
    }
    stage = paired(
        lambda: sub._e214_band32_to_tridiagonal_n512(band),
        lambda: chase(band),
        24,
    )
    trial = parent(data, True)
    checker = list(check_implementation(data, trial))
    del trial
    parent_timing = None
    if checker[0] and equality["matrix"] and stage["paired_saving_median_ms"] > 0:
        parent_timing = paired(
            lambda: parent(data, False),
            lambda: parent(data, True),
            20,
        )
    result = {
        "experiment": "E1105 n512 cross-rank chain cp.async.cg",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "stage_timing": stage,
        "checker": checker,
        "parent_timing": parent_timing,
        "submission_modified": digest() != EXPECTED,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
