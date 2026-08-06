"""Delete the unused 64 coordinate columns from mixed dense complete QR."""

from __future__ import annotations

import inspect
from contextlib import contextmanager

import submission as sub


_SOURCE = inspect.getsource(sub.truncated_range_eigh)
_SOURCE = _SOURCE.replace(
    "def truncated_range_eigh(", "def truncated_range_eigh_active320(", 1
)
_OLD = '''        seed = torch.empty((batch, n, 384), device=matrix.device)
        seed[:, :, :rank] = basis
        seed[:, :, rank:] = eye[:, :, rank:384]
        complete = mixed_qr_active(seed, complete=True, module=None)'''
_NEW = '''        # Householder QR is left-looking: columns rank:384 cannot
        # affect Q[:, :rank].  Factor only the rank320 range basis and let the
        # same complete replay construct its orthogonal complement.
        complete = mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )'''
if _SOURCE.count(_OLD) != 1:
    raise RuntimeError("truncated-range seed block changed")
_SOURCE = _SOURCE.replace(_OLD, _NEW, 1)
_NAMESPACE = {}
exec(_SOURCE, sub.__dict__, _NAMESPACE)
truncated_range_eigh_active320 = _NAMESPACE[
    "truncated_range_eigh_active320"
]


def candidate(data, *, hybrid_solver=None):
    return truncated_range_eigh_active320(
        data,
        power_steps=1,
        projected_solver="owned320",
        tail_values="zero",
        final_newton=True,
        newton_precision="high",
        range_orthogonalization="normalize",
    )


@contextmanager
def patched():
    original = sub.mixed_dense_fast
    sub.mixed_dense_fast = candidate
    try:
        yield
    finally:
        sub.mixed_dense_fast = original

