"""E381: replace generic rank-256 inverse application by owned WMMA TRSM."""

import importlib.util
from pathlib import Path


if __name__ == "submission":
    _spec = importlib.util.spec_from_file_location(
        "e381_production", Path(__file__).resolve().parents[1] / "submission.py"
    )
    assert _spec is not None and _spec.loader is not None
    sub = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sub)
else:
    import submission as sub


_original = sub.block_inverse_triangular_solve


def _candidate(matrix, lower, *, precision="highest"):
    if matrix.shape[-1] == 256:
        return sub._e084_trsm256_tensor_strided(
            matrix,
            lower,
            source_rows=matrix.shape[1],
            source_columns=256,
            row_offset=0,
            column_offset=0,
            rows=matrix.shape[1],
        )
    return _original(matrix, lower, precision=precision)


sub.block_inverse_triangular_solve = _candidate
custom_kernel = sub.custom_kernel

