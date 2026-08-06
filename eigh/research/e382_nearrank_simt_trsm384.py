"""E382: owned FP32 panel TRSM for the rank-384 nearrank checkpoints."""

from functools import lru_cache
import importlib.util
from pathlib import Path

import torch


if __name__ == "submission":
    _spec = importlib.util.spec_from_file_location(
        "e382_production", Path(__file__).resolve().parents[1] / "submission.py"
    )
    assert _spec is not None and _spec.loader is not None
    sub = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sub)
else:
    import submission as sub


_NAME = "e382_right_trsm384_panel32_rows32"


@lru_cache(maxsize=1)
def _kernel():
    source = (
        sub._E084_SIMT_TRSM256_SOURCE
        .replace("constexpr int N = 256;", "constexpr int N = 384;")
        .replace("right_trsm256_strided_panel32_rows32", _NAME)
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, _NAME), _NAME)


@torch.no_grad()
def _solve(matrix, lower):
    batch, rows, _ = matrix.shape
    output = torch.empty_like(matrix)
    _kernel().launch(
        (batch, (rows + 31) // 32, 1),
        (256, 1, 1),
        (matrix, lower, output, batch, rows, 384, 0, 0, rows),
        shared_mem=384 * 32 * 4,
    )
    return output


_original = sub.block_inverse_triangular_solve


def _candidate(matrix, lower, *, precision="highest"):
    if matrix.shape[-1] == 384:
        return _solve(matrix, lower)
    return _original(matrix, lower, precision=precision)


sub.block_inverse_triangular_solve = _candidate
custom_kernel = sub.custom_kernel

