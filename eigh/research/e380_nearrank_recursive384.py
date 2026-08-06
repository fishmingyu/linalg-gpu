"""E380: use the existing GEMM-recursive inverse for rank-384 CQR."""

import importlib.util
from pathlib import Path


if __name__ == "submission":
    _spec = importlib.util.spec_from_file_location(
        "e380_production", Path(__file__).resolve().parents[1] / "submission.py"
    )
    assert _spec is not None and _spec.loader is not None
    sub = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sub)
else:
    import submission as sub


sub._BLOCK_INVERSE_RANKS = sub._BLOCK_INVERSE_RANKS | frozenset((384,))
sub._RECURSIVE_INVERSE_RANKS = (
    sub._RECURSIVE_INVERSE_RANKS | frozenset((384,))
)
sub._RECURSIVE_INVERSE_MIN_BATCH = 60
custom_kernel = sub.custom_kernel

