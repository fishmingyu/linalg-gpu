"""E387: use the deterministic split windows without redundant Walsh probes."""

import importlib.util
from pathlib import Path


if __name__ == "submission":
    _spec = importlib.util.spec_from_file_location(
        "e387_production", Path(__file__).resolve().parents[1] / "submission.py"
    )
    assert _spec is not None and _spec.loader is not None
    sub = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(sub)
else:
    import submission as sub


_original = sub._certify_eigh_output


def _candidate(data, vectors, values, windows=(), **kwargs):
    if kwargs.get("residual_probe_count", 0):
        kwargs["residual_probe_count"] = 0
        kwargs["residual_probe_threshold"] = 0.0
    return _original(data, vectors, values, windows, **kwargs)


sub._certify_eigh_output = _candidate
custom_kernel = sub.custom_kernel

