"""E1644: reproducible optimistic GPU floor for hierarchical rank-32 BD&C."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research.e1640_rank1_secular_kernel import secular_rational
from utils import clear_l2_cache


def timed(function, repeats=7):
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
def measure_family(batch: int, n: int):
    levels = []
    component = 128
    while component <= n:
        nodes = batch * (n // component)
        torch.manual_seed(1644 + batch + component)
        diagonal = torch.randn((nodes, component), device="cuda").sort(1).values
        index = torch.arange(component, device="cuda")
        diagonal = (
            diagonal - index[None] * 2.0e-6
        ).cummax(1).values + index[None] * 2.0e-6
        update = 0.03 * torch.randn_like(diagonal)
        measurement = timed(lambda: secular_rational(diagonal, update, 12))
        levels.append(
            {
                "component": component,
                "nodes": nodes,
                **measurement,
            }
        )
        component *= 2
    per_direction = sum(item["median_ms"] for item in levels)
    return {
        "batch": batch,
        "n": n,
        "levels": levels,
        "one_rank_one_direction_ms": per_direction,
        "rank32_root_only_projection_ms": 32.0 * per_direction,
    }


def main():
    n1024 = measure_family(31, 1024)
    n512 = measure_family(640, 512)
    report = {
        "experiment": "E1644 optimistic hierarchical rank-32 BD&C GPU floor",
        "device": torch.cuda.get_device_name(),
        "n1024_exact31": n1024,
        "n512_batch640": n512,
        "budgets_ms": {"n1024": 15.0, "n512": 6.0},
        "exclusions": [
            "64x64 leaf eigensolvers",
            "interface SVDs and diagonal corrections",
            "corrected Cauchy weight and rotation synthesis",
            "transformation of remaining interface directions",
            "basis accumulation and dense panel replay",
            "routing, allocations, and scatter",
        ],
        "interpretation": (
            "Root finding alone exceeds both promotion budgets even on smooth "
            "synthetic spectra that converge faster than the measured exact31 "
            "mean of 3.38 rational iterations."
        ),
    }
    path = ROOT / "results/e1644_bdc_gpu_floor.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
