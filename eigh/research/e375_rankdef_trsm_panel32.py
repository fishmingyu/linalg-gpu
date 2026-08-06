"""E375: exact-arithmetic panel32 TRSM for the n96/n128 CQRs."""

from functools import lru_cache
import importlib.util
from pathlib import Path

import torch


if __name__ == "submission":
    _spec = importlib.util.spec_from_file_location(
        "e375_production", Path(__file__).resolve().parents[1] / "submission.py"
    )
    assert _spec is not None and _spec.loader is not None
    sub = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sub)
else:
    import submission as sub


@lru_cache(maxsize=None)
def _kernel(n: int):
    old_name = "right_trsm160_block16_rows32"
    name = f"e375_right_trsm{n}_block32_rows32"
    source = (
        sub._N160_FULL_CHOLESKY_SOURCE
        .replace("constexpr int N = 160;", f"constexpr int N = {n};")
        .replace(old_name, name)
        .replace("constexpr int PANEL = 16;", "constexpr int PANEL = 32;")
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def _solve(matrix: torch.Tensor, lower: torch.Tensor, n: int):
    output = torch.empty_like(matrix)
    rows = matrix.shape[1]
    _kernel(n).launch(
        (matrix.shape[0], (rows + 31) // 32, 1),
        (128, 1, 1),
        (matrix, lower, output, matrix.shape[0], rows),
        shared_mem=n * 33 * 4,
    )
    return output


def _solve96(matrix, lower):
    return _solve(matrix, lower, 96)


def _solve128(matrix, lower):
    return _solve(matrix, lower, 128)


sub._rankdef_right_solve96 = _solve96
sub._rankdef_right_solve128 = _solve128
custom_kernel = sub.custom_kernel

