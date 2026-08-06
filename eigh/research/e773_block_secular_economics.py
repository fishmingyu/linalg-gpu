"""Stage economics for the exact31 block-secular n1024 direction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e756_block_secular1024_math import route_masks
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "2d93f7dc0c55ceee0148e237e4c7ca8e06b3c7f6bbcc42548790a26c34692f9b"
OUTPUT = ROOT / "results/e773_block_secular_economics.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def timed(function, repeats=12):
    function()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        clear_l2_cache()
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        output = function()
        end.record()
        end.synchronize()
        samples.append(float(begin.elapsed_time(end)))
        del output
    return {"median_ms": statistics.median(samples), "samples_ms": samples}


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("default stream required")

    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    _, _, _, exact_mask = route_masks(data)
    exact = data[exact_mask].contiguous()
    native = sub._e549_native_band32_mask(exact)
    dense = exact[~native].contiguous()
    native_data = exact[native].contiguous()

    production = timed(lambda: sub._e549_owned_exact1024(exact), repeats=12)
    dense_reduce = timed(
        lambda: sub.dense_to_band32(
            dense,
            precision="tf32",
            save_panels=True,
            symmetric_update=True,
        ),
        repeats=12,
    )
    reduced, panels = sub.dense_to_band32(
        dense,
        precision="tf32",
        save_panels=True,
        symmetric_update=True,
    )
    band = torch.cat((reduced, native_data), dim=0)
    halves = torch.cat(
        (band[:, :512, :512], band[:, 512:, 512:]), dim=0
    ).contiguous()
    half_solver = timed(
        lambda: sub._mixed512_owned_exact_packed(
            halves[:0], halves, 0
        )[1],
        repeats=12,
    )
    _, half_output = sub._mixed512_owned_exact_packed(
        halves[:0], halves, 0
    )
    half_q, _ = half_output
    # A secular merge emits one n1024 band-basis Q.  Use a contiguous tensor
    # with the same batch/layout to isolate the unchanged dense-panel replay.
    representative_q = torch.zeros_like(band)
    representative_q[:, :512, :512] = half_q[: band.shape[0]]
    representative_q[:, 512:, 512:] = half_q[band.shape[0] :]
    panel_back = timed(
        lambda: sub.dense_panel_backtransform(
            representative_q[: dense.shape[0]].contiguous(),
            panels,
            precision="highest",
        ),
        repeats=12,
    )

    fixed_before_merge = (
        dense_reduce["median_ms"]
        + half_solver["median_ms"]
        + panel_back["median_ms"]
    )
    current = production["median_ms"]
    result = {
        "experiment": "E773 block-secular exact31 economics",
        "submission_sha256": EXPECTED_HASH,
        "counts": {
            "exact": int(exact.shape[0]),
            "dense_reduced": int(dense.shape[0]),
            "native_band": int(native_data.shape[0]),
            "half_matrices": int(halves.shape[0]),
        },
        "production_exact31": production,
        "dense_to_band20": dense_reduce,
        "owned_half_solver62": half_solver,
        "dense_panel_back20": panel_back,
        "fixed_before_secular_merge_ms": fixed_before_merge,
        "merge_budget_to_match_production_ms": current - fixed_before_merge,
        "merge_budget_for_5ms_parent_stage_gain_ms": (
            current - fixed_before_merge - 5.0
        ),
        "merge_budget_for_10ms_parent_stage_gain_ms": (
            current - fixed_before_merge - 10.0
        ),
        "submission_modified": False,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
