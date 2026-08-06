"""Use the authoritative complete Householder QR without a preliminary CQR."""

from __future__ import annotations

import inspect
from contextlib import contextmanager

import submission as sub


_SOURCE = inspect.getsource(sub._clustered512_eigh_qr)
_SOURCE = _SOURCE.replace(
    "def _clustered512_eigh_qr(", "def candidate(", 1
)
_OLD = '''    low = clustered_low_projector_512(data, rank=rank)
    low = cholesky_orthonormalize(
        low, passes=1, ridge=1.0e-6, inverse_precision="high"
    )
    torch.set_float32_matmul_precision("highest")'''
_NEW = '''    low = clustered_low_projector_512(data, rank=rank)
    # CQR changes only the basis inside range(P).  The following purification
    # preserves that range and the complete Householder QR is the
    # authoritative factorization, so the preliminary CQR is redundant.
    torch.set_float32_matmul_precision("highest")'''
if _SOURCE.count(_OLD) != 1:
    raise RuntimeError("clustered CQR block changed")
_SOURCE = _SOURCE.replace(_OLD, _NEW, 1)
_NAMESPACE = {}
exec(_SOURCE, sub.__dict__, _NAMESPACE)
candidate = _NAMESPACE["candidate"]


@contextmanager
def patched():
    original = sub._clustered512_eigh_qr
    sub._clustered512_eigh_qr = candidate
    try:
        yield
    finally:
        sub._clustered512_eigh_qr = original

