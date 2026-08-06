"""Aggressive warm-start polynomial for mixed512 alternating spectrum."""

from __future__ import annotations

import inspect
from contextlib import contextmanager

import submission as sub


_SOURCE = inspect.getsource(sub._e211_mixed_spectrum512)
_SOURCE = _SOURCE.replace(
    "def _e211_mixed_spectrum512(data: torch.Tensor) -> output_t:",
    "def candidate(data: torch.Tensor, *, total_steps: int = 12, "
    "aggressive_steps: int = 8, coefficient: float = 1.8) -> output_t:",
    1,
)
_OLD = '''        for _ in range(19):
            square = sign @ sign
            sign = torch.baddbmm(
                sign, sign, square, beta=1.5, alpha=-0.5
            )'''
_NEW = '''        for iteration in range(total_steps):
            square = sign @ sign
            local_coefficient = (
                coefficient if iteration < aggressive_steps else 1.5
            )
            sign = torch.baddbmm(
                sign,
                sign,
                square,
                beta=local_coefficient,
                alpha=-(local_coefficient - 1.0),
            )'''
if _SOURCE.count(_OLD) != 1:
    raise RuntimeError("spectrum sign loop changed")
_SOURCE = _SOURCE.replace(_OLD, _NEW, 1)
_NAMESPACE = {}
exec(_SOURCE, sub.__dict__, _NAMESPACE)
candidate = _NAMESPACE["candidate"]


@contextmanager
def patched(**configuration):
    original = sub._e211_mixed_spectrum512
    sub._e211_mixed_spectrum512 = (
        lambda data: candidate(data, **configuration)
    )
    try:
        yield
    finally:
        sub._e211_mixed_spectrum512 = original

