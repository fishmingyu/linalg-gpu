"""Post-integration A/B: ordered n320 MGS baseline versus current E460."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import functools
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation
from research.bw458_n320_parallel_mgs import matrix_for, paired


NAME = "bw460_n320_solve23_ordered_baseline"


@functools.cache
def ordered_kernel():
    source = sub._e147_solve320_source().replace(
        sub._E147_SOLVE320_NAME, NAME
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, NAME), NAME)


@torch.no_grad()
def ordered_leaf(matrix: torch.Tensor):
    batch = matrix.shape[0]
    vectors = torch.empty_like(matrix)
    values = torch.empty((batch, 320), device=matrix.device)
    saved = torch.empty_like(matrix)
    diagonal = torch.empty_like(values)
    off_diagonal = torch.empty_like(values)
    timers = torch.empty((batch, 5), device=matrix.device, dtype=torch.int64)
    sub._e147_reduce320_kernel().launch(
        (batch, 1, 1),
        (1024, 1, 1),
        (matrix, saved, diagonal, off_diagonal, timers),
        shared_mem=sub._E147_REDUCE320_SHARED_BYTES,
    )
    ordered_kernel().launch(
        (batch * 2, 1, 1),
        (512, 1, 1),
        (saved, diagonal, off_diagonal, vectors, values, timers),
        shared_mem=sub._E147_SOLVE320_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values


@contextmanager
def ordered_parent():
    original = sub.owned_eigh_n320
    sub.owned_eigh_n320 = ordered_leaf
    try:
        yield
    finally:
        sub.owned_eigh_n320 = original


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=32)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/bw460_n320_integrated_ab.json"),
    )
    args = parser.parse_args()
    data = matrix_for()

    def baseline():
        with ordered_parent():
            return sub.custom_kernel(data)

    def candidate():
        return sub.custom_kernel(data)

    record = paired(baseline, candidate, args.pairs)
    output = candidate()
    checker = check_implementation(data, output)
    result = {
        "device": torch.cuda.get_device_name(),
        "baseline": "ordered n320 adjacent MGS",
        "candidate": "integrated two-color n320 adjacent MGS",
        "queue": "single current/default CUDA queue",
        "parent_timing": record,
        "checker": checker,
        "decision": (
            "keep integrated"
            if checker[0]
            and record["median_paired_delta_ms"] <= -0.15
            and record["faster_pairs"] >= 20
            else "revert or gather more evidence"
        ),
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
