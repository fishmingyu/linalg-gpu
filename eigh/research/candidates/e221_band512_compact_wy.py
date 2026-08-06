"""Research candidate: E220 plus all-tf32x3 compact-WY band32 replay."""

from __future__ import annotations

import torch

import submission as _base
from research import prototype_exact1024 as _prototype


@torch.no_grad()
def _compact_band32_backtransform(
    vectors: torch.Tensor,
    reflectors: torch.Tensor,
    **_: object,
) -> torch.Tensor:
    return _prototype.band32_backtransform_precomputed_wy_n512(
        vectors,
        reflectors,
        precision_pattern=(True, True, True),
    )


_base._e095_band32_backtransform = _compact_band32_backtransform
custom_kernel = _base.custom_kernel

