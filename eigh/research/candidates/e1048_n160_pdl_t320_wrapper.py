"""Local validation wrapper for E1048; production source remains E1046."""

import importlib.util as _importlib_util
from pathlib import Path as _Path
import sys as _sys


_root = _Path(__file__).resolve().parents[2]
_spec = _importlib_util.spec_from_file_location(
    "_e1048_base_submission", _root / "submission.py"
)
_submission = _importlib_util.module_from_spec(_spec)
_spec.loader.exec_module(_submission)

# The research module imports ``submission``.  The benchmark loader installs
# this wrapper under that name, so temporarily expose the independently loaded
# E1046 module while constructing the candidate kernel.
_wrapper = _sys.modules.get("submission")
_sys.modules["submission"] = _submission
try:
    from research.e1048_n160_pdl_t320 import candidate as _candidate
finally:
    if _wrapper is None:
        del _sys.modules["submission"]
    else:
        _sys.modules["submission"] = _wrapper

_submission._e107_eigh160 = _candidate
custom_kernel = _submission.custom_kernel
