"""E594: use 63-wide bulge supports for the n1024 B32 chase.

The input is already B32, hence also B63.  A wider reflector support roughly
halves the serial reflector-chain depth per output column.  This prototype
measures only the chase and validates the resulting tridiagonal spectrum; it
does not patch the submission or implement the matching eigenvector replay.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.b200_band32_safe_quad import safe_source
from utils import clear_l2_cache


EXPECTED_HASH = "1862646e82a51ee4fb477f88e80a951b653b6a1795d4c6f8c77e442eb1333acc"
NAME = "research_e594_band63_n1024_cluster4_safe_quad"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def exact_input() -> torch.Tensor:
    data = generate_input(60, 1024, 2, 770044, "mixed")
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    dense = (
        (dynamic > 1.0e3)
        & (dynamic < 1.0e6)
        & (ratio.abs() < 0.5)
    )
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    return data[~(dense | repeated | clustered)].contiguous()


def common_band(exact: torch.Tensor) -> torch.Tensor:
    native = sub._e549_native_band32_mask(exact)
    reduced, _ = sub.dense_to_band32(
        exact[~native].contiguous(), precision="tf32", save_panels=False
    )
    return torch.cat((reduced, exact[native].contiguous()), dim=0)


def kernel() -> sub.CUDAKernel:
    source = safe_source(NAME, quad=True)
    source = source.replace(
        "constexpr int bandwidth = 32;", "constexpr int bandwidth = 63;"
    ).replace(
        "constexpr int max_blocks = 32;", "constexpr int max_blocks = 17;"
    )
    if "constexpr int bandwidth = 63;" not in source:
        raise RuntimeError("bandwidth rewrite failed")
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def chase(matrix: torch.Tensor):
    output = matrix.clone()
    reflectors = torch.empty(
        (matrix.shape[0], 1024, 17, 64),
        device=matrix.device,
        dtype=torch.float32,
    )
    kernel().launch(
        (matrix.shape[0] * 4, 1, 1),
        (1024, 1, 1),
        (output, reflectors),
    )
    return output, reflectors


def timed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    exact = exact_input()
    band = common_band(exact)
    candidate, _ = chase(band[:1].contiguous())
    reference, _ = sub._e549_band32_to_tridiagonal_n1024(
        band[:1].contiguous()
    )

    def off_tridiagonal_max(matrix: torch.Tensor) -> float:
        diagonal = matrix.diagonal(dim1=-2, dim2=-1)
        lower = matrix.diagonal(offset=-1, dim1=-2, dim2=-1)
        tri = torch.diag_embed(diagonal)
        tri += torch.diag_embed(lower, offset=-1)
        tri += torch.diag_embed(lower, offset=1)
        return float((matrix - tri).abs().max().item())

    candidate_values = torch.linalg.eigvalsh(candidate.double())
    reference_values = torch.linalg.eigvalsh(reference.double())
    scale = reference_values.abs().max().clamp_min(1.0e-30)
    spectrum_relative = float(
        ((candidate_values - reference_values).abs().max() / scale).item()
    )
    print(
        "structure",
        {
            "candidate_off_tridiagonal_max": off_tridiagonal_max(candidate),
            "reference_off_tridiagonal_max": off_tridiagonal_max(reference),
            "relative_spectrum_difference": spectrum_relative,
        },
        flush=True,
    )

    for batch in (1, 31):
        local = band[:batch].contiguous()
        for _ in range(3):
            chase(local)
        samples = [timed(lambda local=local: chase(local)) for _ in range(16)]
        print(
            "timing",
            {
                "batch": batch,
                "median_ms": statistics.median(samples),
                "minimum_ms": min(samples),
                "samples_ms": samples,
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
