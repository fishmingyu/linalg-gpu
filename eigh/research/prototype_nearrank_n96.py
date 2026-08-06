"""Higher-accuracy owned n96 leaf for nearrank1024."""

from __future__ import annotations

from functools import lru_cache

import torch

import submission as sub


@lru_cache(maxsize=None)
def _kernel(steps: int):
    source = sub._paired_packed_update_source(
        sub._N96_PACKED_TILED_SOURCE, wide=False
    ).replace("step < 27", f"step < {steps}")
    wy_begin = source.index(
        "  // Apply normalized reflectors in reverse blocks of WY_BLOCK."
    )
    direct_store = '''  // Sturm bisection emits ascending columns.
  for (int index = tid; index < N * N; index += blockDim.x) {
    const int row = index / N;
    const int column = index - row * N;
    output_q[(matrix_id * N + row) * N + column] = q[row * N + column];
  }
  if (tid == 0) timers[matrix_id * 5 + 4] = clock64();
}
'''
    source = source[:wy_begin] + direct_store
    name = f"research_nearrank_n96_s{steps}"
    source = source.replace(
        "tridiagonal96_packed_tiled_singlecta", name
    )
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, name), name)


@torch.no_grad()
def eigh_n96(data: torch.Tensor, *, steps: int = 24):
    vectors = torch.empty_like(data)
    values = torch.empty(data.shape[:-1], device=data.device)
    saved = torch.empty_like(data)
    timers = torch.empty((data.shape[0], 5), device=data.device, dtype=torch.int64)
    _kernel(steps).launch(
        (data.shape[0], 1, 1),
        (256, 1, 1),
        (data, vectors, values, saved, timers, 2.0e-7),
        shared_mem=sub._N96_SHARED_BYTES,
    )
    return sub._tensor_wy_backtransform_saved_(vectors, saved), values

