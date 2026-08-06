"""E373: tensor-core panel updates for rankdef/LAPACK small TRSMs.

The diagonal 16x16 panel remains an FP32 forward solve.  Only the independent
trailing rank-16 updates move from scalar FMAs to TF32 tensor-core MMA, exactly
as in the production n256 CQR path.
"""

from functools import lru_cache
import importlib.util
from pathlib import Path

import torch


if __name__ == "submission":
    _spec = importlib.util.spec_from_file_location(
        "e373_production", Path(__file__).resolve().parents[1] / "submission.py"
    )
    assert _spec is not None and _spec.loader is not None
    sub = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sub)
else:
    import submission as sub


@lru_cache(maxsize=None)
def _tensor_trsm_kernel(n: int):
    name = f"e373_right_trsm{n}_wmma_tf32x1_w4"
    source = (
        sub._E084_TENSOR_TRSM256_SOURCE
        .replace("constexpr int N = 256;", f"constexpr int N = {n};")
        .replace("right_trsm256_wmma_tf32x1_w4", name)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def _solve(matrix: torch.Tensor, lower: torch.Tensor, n: int) -> torch.Tensor:
    batch, rows, _ = matrix.shape
    output = torch.empty_like(matrix)
    _tensor_trsm_kernel(n).launch(
        (batch, (rows + 31) // 32, 1),
        (128, 1, 1),
        (
            matrix,
            lower,
            output,
            batch,
            rows,
            n,
            0,
            0,
            rows,
            n,
            0,
        ),
        shared_mem=(n * 32 + 4 * 3 * 256) * 4,
    )
    return output


def _solve96(matrix: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
    return _solve(matrix, lower, 96)


def _solve128(matrix: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
    return _solve(matrix, lower, 128)


def _solve192(matrix: torch.Tensor, lower: torch.Tensor) -> torch.Tensor:
    return _solve(matrix, lower, 192)


sub._rankdef_right_solve96 = _solve96
sub._rankdef_right_solve128 = _solve128
sub._rankdef_right_solve192 = _solve192
custom_kernel = sub.custom_kernel

