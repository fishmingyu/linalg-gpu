"""E1256: retain only the live previous-panel plus trailing update tiles."""

from functools import lru_cache
from pathlib import Path

import torch

import submission as sub
from research import e1255_inplace_active_dense_to_band as base


@lru_cache(maxsize=None)
def trailing_pairs(device_index, tiles, first_row_tile):
    rows, columns = [], []
    for row in range(first_row_tile, tiles):
        for column in range(row, tiles):
            rows.append(row)
            columns.append(column)
    device = torch.device("cuda", device_index)
    return (
        torch.tensor(rows, device=device, dtype=torch.int32),
        torch.tensor(columns, device=device, dtype=torch.int32),
    )


@torch.no_grad()
def candidate_update(matrix, panel, triangular, *, active_start, precision):
    batch, n, _ = matrix.shape
    panel_rows = n - active_start
    tiles = (n + 63) // 64
    product = torch.empty((batch, n, sub.BLOCK), device=matrix.device)
    sub._compact_matrix_panel_kernel[(batch, tiles)](
        matrix, panel, product, n, active_start, panel_rows,
        block_m=64, block_k=64, use_tf32x3=precision == "tf32x3",
        num_warps=8, num_stages=3,
    )
    control = torch.empty((batch, 32, 32), device=matrix.device)
    sub._compact_control_once_kernel[(batch,)](
        product, panel, triangular, control, n, active_start, panel_rows,
        block_k=64, num_warps=8, num_stages=2,
    )
    companion = torch.empty_like(product)
    sub._compact_companion_apply_kernel[(batch, tiles)](
        product, panel, triangular, control, companion, n, active_start,
        panel_rows, block_m=64, num_warps=8, num_stages=2,
    )
    device_index = matrix.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    # The established B32 invariant means rows before panel_start have no
    # coupling to the current V support.  Keep the tile containing
    # panel_start because active_start can bisect a 64x64 update tile.
    panel_start = active_start - 32
    pair_rows, pair_columns = trailing_pairs(
        device_index, tiles, panel_start // 64
    )
    sub._e549_symmetric_update_upper_kernel[(batch, pair_rows.numel())](
        matrix, panel, companion, matrix, pair_rows, pair_columns, n,
        active_start, panel_rows, block=64,
        use_tf32x3=precision == "tf32x3", num_warps=8, num_stages=2,
    )
    return matrix


if __name__ == "__main__":
    base.candidate_update = candidate_update
    base.OUTPUT = Path(__file__).resolve().parents[1] / (
        "results/e1256_inplace_trailing_dense_to_band.json"
    )
    base.main()
