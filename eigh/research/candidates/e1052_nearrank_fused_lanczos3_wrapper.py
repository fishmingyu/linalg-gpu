"""Local validation wrapper for E1052; production source remains E1048."""

import importlib.util as _importlib_util
from pathlib import Path as _Path
import sys as _sys


_root = _Path(__file__).resolve().parents[2]
_spec = _importlib_util.spec_from_file_location(
    "_e1052_base_submission", _root / "submission.py"
)
_submission = _importlib_util.module_from_spec(_spec)
_spec.loader.exec_module(_submission)

_wrapper = _sys.modules.get("submission")
_sys.modules["submission"] = _submission
try:
    from research.e1052_nearrank_fused_lanczos3 import fused_stats as _fused_stats
finally:
    if _wrapper is None:
        del _sys.modules["submission"]
    else:
        _sys.modules["submission"] = _wrapper

_submission.stochastic_lanczos_stats = _fused_stats
custom_kernel = _submission.custom_kernel
