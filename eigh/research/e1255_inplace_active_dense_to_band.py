"""E1255: in-place active-triangle compact update for mixed1024 exact rows."""

from contextlib import contextmanager
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "8e47ad00bc49087fd3d0a2ffda4b46fe6dd62b453dfedf976b235a1499f6f165"
OUTPUT = ROOT / "results/e1255_inplace_active_dense_to_band.json"
ORIGINAL = sub._e549_symmetric_compact_block_update


@lru_cache(maxsize=None)
def active_pairs(device_index, tiles, first_column_tile):
    rows, columns = [], []
    for row in range(tiles):
        for column in range(max(row, first_column_tile), tiles):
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
    # If active_start is inside a tile, that tile must remain live.  Every
    # upper-triangle tile to its left has V_r=V_c=0 and therefore update=0.
    first_column_tile = active_start // 64
    pair_rows, pair_columns = active_pairs(
        device_index, tiles, first_column_tile
    )
    sub._e549_symmetric_update_upper_kernel[(batch, pair_rows.numel())](
        matrix, panel, companion, matrix, pair_rows, pair_columns, n,
        active_start, panel_rows, block=64,
        use_tf32x3=precision == "tf32x3", num_warps=8, num_stages=2,
    )
    return matrix


@contextmanager
def patched(candidate):
    sub._e549_symmetric_compact_block_update = (
        candidate_update if candidate else ORIGINAL
    )
    try:
        yield
    finally:
        sub._e549_symmetric_compact_block_update = ORIGINAL


@torch.no_grad()
def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(base, candidate, pairs):
    base(); candidate(); torch.cuda.synchronize()
    samples = {"base": [], "candidate": []}
    savings = []
    for index in range(pairs):
        order = (("base", base), ("candidate", candidate))
        if index & 1:
            order = tuple(reversed(order))
        local = {}
        for label, function in order:
            local[label] = elapsed(function)
            samples[label].append(local[label])
        savings.append(local["base"] - local["candidate"])
    return {
        "base_median_ms": statistics.median(samples["base"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(digest)
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )

    captured = []
    original_exact = sub._e549_owned_exact1024

    def capture(matrix):
        captured.append(matrix)
        return original_exact(matrix)

    sub._e549_owned_exact1024 = capture
    try:
        sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub._e549_owned_exact1024 = original_exact
    exact = captured[0]
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()

    def stage(candidate):
        with patched(candidate):
            return sub.dense_to_band32(
                dense, precision="tf32", save_panels=True,
                symmetric_update=True, cluster_gram=True,
            )

    base_band, _ = stage(False)
    candidate_band, _ = stage(True)
    band_max_abs = float((base_band - candidate_band).abs().amax())
    production = parent(data, False)
    proposed = parent(data, True)
    checker = list(check_implementation(data, proposed))
    result = {
        "experiment": "E1255 in-place active dense-to-band update",
        "submission_sha256": EXPECTED,
        "exact_count": exact.shape[0],
        "dense_count": dense.shape[0],
        "band_max_abs": band_max_abs,
        "q_max_abs": float((production[0] - proposed[0]).abs().amax()),
        "l_max_abs": float((production[1] - proposed[1]).abs().amax()),
        "checker": checker,
        "stage_timing": paired(lambda: stage(False), lambda: stage(True), 24),
        "parent_timing": paired(
            lambda: parent(data, False), lambda: parent(data, True), 24
        ),
        "decision": "PROMOTE_TO_ROTATIONS" if checker[0] else "NO_GO",
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
