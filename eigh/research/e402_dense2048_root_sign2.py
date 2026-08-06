"""Guarded dense2048 candidate with two root FP16 sign iterations."""

from __future__ import annotations

from contextlib import contextmanager

import submission as sub


@contextmanager
def patched():
    original = sub.spectral_split_eigh_2048

    def candidate(data, *args, **kwargs):
        # The production n2048 dense-cond1 caller currently requests three
        # root sign iterations and five child iterations.  Change only that
        # root budget; all range/CQR, leaf, Newton, and certificate work is
        # unchanged.
        if data.shape[-1] == 2048 and kwargs.get("sign_iterations") == 3:
            kwargs = dict(kwargs)
            kwargs["sign_iterations"] = 2
        return original(data, *args, **kwargs)

    sub.spectral_split_eigh_2048 = candidate
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = original

