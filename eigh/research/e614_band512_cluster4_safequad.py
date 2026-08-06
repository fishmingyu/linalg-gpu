"""E614: race-free cluster4 safe-quad topology for mixed512 native bands."""

from __future__ import annotations

import contextlib
from functools import cache
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.b200_band32_safe_quad import safe_source
from research.e605_chain_named_barrier_parent import pairs


NAME = "research_e614_band32_n512_cluster4_safequad"
ORIGINAL = sub._e214_band32_to_tridiagonal_n512


@cache
def kernel() -> sub.CUDAKernel:
    source = safe_source(NAME, quad=True).replace(
        "constexpr int n = 1024;", "constexpr int n = 512;"
    ).replace(
        "constexpr int max_blocks = 32;", "constexpr int max_blocks = 16;"
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.zeros(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@torch.no_grad()
def stable_chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.zeros(
        (matrix.shape[0], 512, 16, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    sub._e184_n512_cluster2_kernel().launch(
        (matrix.shape[0] * 2, 1, 1),
        (512, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


@contextlib.contextmanager
def patched(enabled: bool):
    sub._e214_band32_to_tridiagonal_n512 = chase if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_band(data: torch.Tensor) -> torch.Tensor:
    captured = []

    def wrapper(matrix: torch.Tensor):
        captured.append(matrix.clone())
        return ORIGINAL(matrix)

    sub._e214_band32_to_tridiagonal_n512 = wrapper
    try:
        sub.custom_kernel(data)
    finally:
        sub._e214_band32_to_tridiagonal_n512 = ORIGINAL
    if len(captured) != 1:
        raise RuntimeError(f"expected one band wave, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def main() -> None:
    data = generate_input(640, 512, 2, 770043, "mixed")
    band = capture_band(data)
    reference = stable_chase(band)
    for trial in range(16):
        output = chase(band)
        torch.cuda.synchronize()
        row = {
            "trial": trial,
            "tridiagonal_bitwise": torch.equal(output[0], reference[0]),
            "reflectors_bitwise": torch.equal(output[1], reference[1]),
            "tridiagonal_max_abs": float((output[0] - reference[0]).abs().max()),
            "reflectors_max_abs": float((output[1] - reference[1]).abs().max()),
        }
        print("stability", row, flush=True)
        if not row["tridiagonal_bitwise"] or not row["reflectors_bitwise"]:
            raise SystemExit("candidate differs from stable cluster2")
    stage = pairs(lambda: ORIGINAL(band), lambda: chase(band), 24)
    print("stage_timing", stage, flush=True)
    if stage["paired_saving_median_ms"] < 0.25:
        print("decision REJECT_BELOW_STAGE_GATE", flush=True)
        return
    production = parent(data, False)
    candidate = parent(data, True)
    print(
        "checks",
        {"production": check_implementation(data, production),
         "candidate": check_implementation(data, candidate)},
        flush=True,
    )
    print(
        "parent_timing",
        pairs(lambda: parent(data, False), lambda: parent(data, True), 32),
        flush=True,
    )


if __name__ == "__main__":
    main()
