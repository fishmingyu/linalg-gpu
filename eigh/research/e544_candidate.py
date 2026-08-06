"""Submission-shaped wrapper for the E543 mixed1024 candidate."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys


_path = Path(__file__).resolve().parents[1] / "submission.py"
_spec = importlib.util.spec_from_file_location("_e544_production", _path)
if _spec is None or _spec.loader is None:
    raise ImportError(_path)
_production = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_production)

# The research helper imports the ordinary ``submission`` name.  Under the
# evaluator this wrapper itself owns that name, so temporarily expose the
# independently loaded production module while importing the helper tree.
_wrapper = sys.modules.get("submission")
sys.modules["submission"] = _production
try:
    import research.e542_mixed1024_tri_polar as _candidate
finally:
    if _wrapper is None:
        del sys.modules["submission"]
    else:
        sys.modules["submission"] = _wrapper
_candidate.sub = _production


_candidate.POLAR_PRECISION = "high"
_candidate.TRI_STEPS = 42
_candidate.POLAR_STEPS = 2


def _mixed(data, repeated, stats):
    return _candidate.candidate(data, repeated, stats)


_production._mixed_1024_repeated_partitioned = _mixed
custom_kernel = _production.custom_kernel
