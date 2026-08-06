"""Sweep the shared column-normalization Triton mapping on full parents."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "1486741225c9411a05ddab70ad437f951248459dc765375da1257b6b30f5bed4"
OUTPUT = ROOT / "results/e1306_normalize_tiling_sweep.json"
ORIGINAL = sub.normalize_columns_
CONFIGS = {
    "c8w4": (8, 4),
    "c8w8": (8, 8),
    "c16w4": (16, 4),
    "c32w4": (32, 4),
    "c32w8": (32, 8),
}


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(matrix: torch.Tensor, config: tuple[int, int]) -> torch.Tensor:
    if matrix.ndim != 3 or matrix.dtype is not torch.float32 or not matrix.is_cuda:
        raise ValueError("matrix must be a rank-3 CUDA torch.float32 tensor")
    if not matrix.is_contiguous():
        raise ValueError("matrix must be contiguous")
    batch, rows, columns = matrix.shape
    block_columns, warps = config
    launch_pdl = torch.cuda.get_device_capability()[0] >= 9
    sub._normalize_columns_kernel[
        (batch * sub.triton.cdiv(columns, block_columns),)
    ](
        matrix,
        rows=rows,
        columns=columns,
        block_rows=sub.triton.next_power_of_2(rows),
        block_columns=block_columns,
        num_warps=warps,
        num_stages=1,
        launch_pdl=launch_pdl,
    )
    return matrix


@contextmanager
def patched(config: tuple[int, int] | None):
    if config is None:
        sub.normalize_columns_ = ORIGINAL
    else:
        sub.normalize_columns_ = lambda matrix, **_: candidate(matrix, config)
    try:
        yield
    finally:
        sub.normalize_columns_ = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, config: tuple[int, int] | None):
    with patched(config):
        return sub.custom_kernel(data)


def equality(left, right):
    return {
        "q": bool(torch.equal(left[0], right[0])),
        "l": bool(torch.equal(left[1], right[1])),
        "q_max_abs": float((left[0] - right[0]).abs().amax()),
        "l_max_abs": float((left[1] - right[1]).abs().amax()),
    }


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    cases = {
        "dense1024": generate_input(
            60, 1024, 2, benchmark_input_seed(75342), "dense"
        ),
        "nearrank1024": generate_input(
            60, 1024, 0, benchmark_input_seed(770005), "nearrank"
        ),
    }
    baselines = {name: parent(data, None) for name, data in cases.items()}
    result = {
        "experiment": "E1306 shared normalize_columns tiling sweep",
        "submission_sha256": EXPECTED,
        "baseline": {"block_columns": 16, "warps": 8},
        "configs": {},
    }
    for label, config in CONFIGS.items():
        row = {"config": list(config), "cases": {}}
        try:
            for name, data in cases.items():
                trial = parent(data, config)
                eq = equality(baselines[name], trial)
                check = list(check_implementation(data, trial))
                del trial
                timing = None
                if check[0]:
                    timing = paired(
                        lambda data=data: parent(data, None),
                        lambda data=data, config=config: parent(data, config),
                        8,
                    )
                row["cases"][name] = {
                    "equality": eq,
                    "checker": check,
                    "timing": timing,
                }
                print(label, name, json.dumps(row["cases"][name]), flush=True)
        except Exception as error:
            row["error"] = f"{type(error).__name__}: {error}"
            print(label, row["error"], flush=True)
        result["configs"][label] = row
        OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
