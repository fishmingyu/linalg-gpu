"""E1637: block divide-and-conquer rank/update and GEMM floor audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks
from utils import clear_l2_cache


EXPECTED_HASH = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"


def timed(function, repeats: int = 8) -> dict:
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
    return {
        "median_ms": statistics.median(samples),
        "minimum_ms": min(samples),
        "samples_ms": samples,
    }


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    _, _, _, band, _ = prepare_band(exact_data)

    batch, n, _ = band.shape
    block = 32
    blocks = n // block
    block_ids = torch.arange(blocks, device=band.device)
    rows = block_ids[:, None] * block + torch.arange(block, device=band.device)
    diagonal_blocks = band[:, rows[:, :, None], rows[:, None, :]].reshape(
        batch * blocks, block, block
    )
    left_rows = rows[:-1]
    right_rows = rows[1:]
    coupling_blocks = band[
        :, left_rows[:, :, None], right_rows[:, None, :]
    ].reshape(batch * (blocks - 1), block, block)

    singular_values = torch.linalg.svdvals(coupling_blocks)
    relative = singular_values / singular_values[:, :1].clamp_min(1.0e-30)
    rank_thresholds = {}
    for threshold in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        ranks = (relative > threshold).sum(dim=1)
        rank_thresholds[f"{threshold:.0e}"] = {
            "minimum": int(ranks.min()),
            "median": float(ranks.float().median()),
            "maximum": int(ranks.max()),
            "mean": float(ranks.float().mean()),
        }

    block64 = 64
    blocks64 = n // block64
    ids64 = torch.arange(blocks64, device=band.device)
    rows64 = ids64[:, None] * block64 + torch.arange(block64, device=band.device)
    left64 = rows64[:-1]
    right64 = rows64[1:]
    coupling64 = band[:, left64[:, :, None], right64[:, None, :]].reshape(
        batch * (blocks64 - 1), block64, block64
    )
    singular64 = torch.linalg.svdvals(coupling64)
    relative64 = singular64 / singular64[:, :1].clamp_min(1.0e-30)
    rank64_thresholds = {}
    for threshold in (1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6):
        ranks = (relative64 > threshold).sum(dim=1)
        rank64_thresholds[f"{threshold:.0e}"] = {
            "minimum": int(ranks.min()),
            "median": float(ranks.float().median()),
            "maximum": int(ranks.max()),
            "mean": float(ranks.float().mean()),
        }

    index = torch.arange(n, device=band.device)
    distance = (index[:, None] - index[None, :]).abs()
    structural_bandwidth = torch.where(
        band != 0.0, distance[None], torch.zeros((), device=band.device)
    ).amax(dim=2).amax(dim=1)

    diagonal64 = band[:, rows64[:, :, None], rows64[:, None, :]].reshape(
        batch * blocks64, block64, block64
    )

    leaf_vectors = torch.empty_like(diagonal_blocks)
    leaf_values = torch.empty((diagonal_blocks.shape[0], block), device=band.device)

    def owned_leaf_eigh():
        sub._e951_n32_jacobi_kernel().launch(
            (diagonal_blocks.shape[0], 1, 1),
            (512, 1, 1),
            (
                diagonal_blocks,
                leaf_vectors,
                leaf_values,
                diagonal_blocks.shape[0],
            ),
        )
        return leaf_vectors, leaf_values

    def system_leaf64_eigh():
        return torch.linalg.eigh(diagonal64)

    state = torch.randn_like(band)
    transform = torch.randn_like(band) * (n ** -0.5)

    def gemm_chain(steps: int, precision: str):
        previous = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision(precision)
        try:
            value = state
            for _ in range(steps):
                value = value @ transform
            return value
        finally:
            torch.set_float32_matmul_precision(previous)

    timings = {
        "owned_992x_n32_leaf_eigh": timed(owned_leaf_eigh),
        "system_496x_n64_leaf_eigh": timed(system_leaf64_eigh),
        "one_batched_n1024_gemm_high": timed(lambda: gemm_chain(1, "high")),
        "sixteen_dependent_gemms_high": timed(
            lambda: gemm_chain(16, "high"), repeats=6
        ),
        "thirtytwo_dependent_gemms_high": timed(
            lambda: gemm_chain(32, "high"), repeats=6
        ),
        "sixtyfour_dependent_gemms_high": timed(
            lambda: gemm_chain(64, "high"), repeats=6
        ),
        "sixteen_dependent_gemms_highest": timed(
            lambda: gemm_chain(16, "highest"), repeats=6
        ),
        "thirtytwo_dependent_gemms_highest": timed(
            lambda: gemm_chain(32, "highest"), repeats=6
        ),
    }

    report = {
        "experiment": "E1637 block divide-and-conquer feasibility floor",
        "submission_sha256": digest,
        "shape": list(band.shape),
        "block_size": block,
        "block_count": blocks,
        "coupling_block_count": int(coupling_blocks.shape[0]),
        "relative_coupling_rank": rank_thresholds,
        "block64_count": blocks64,
        "block64_coupling_count": int(coupling64.shape[0]),
        "block64_relative_coupling_rank": rank64_thresholds,
        "structural_bandwidth": {
            "minimum": int(structural_bandwidth.min()),
            "median": float(structural_bandwidth.float().median()),
            "maximum": int(structural_bandwidth.max()),
            "values": structural_bandwidth.cpu().tolist(),
        },
        "timings": timings,
        "current_chase_solve_sparse_replay_ms": 22.2105,
        "promotion_budget_ms": 15.0,
    }
    path = ROOT / "results/e1637_bdc_feasibility_floor.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
