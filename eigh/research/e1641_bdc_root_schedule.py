"""E1641: screen short scalar-secular schedules on difficult exact1024 rows."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks
from research.e1638_bdc_secular_reference import bdc_reference


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    _, _, _, band, _ = prepare_band(exact_data)
    indices = (2, 5, 12, 19, 20, 27)
    sample = band[list(indices)].contiguous()

    tests = {}
    for threshold in (1.0e-2, 3.0e-3):
        for iterations in (8, 12, 16, 20):
            q, l, diagnostics = bdc_reference(
                sample,
                block=64,
                relative_svd_threshold=threshold,
                secular_iterations=iterations,
            )
            tests[f"t{threshold:.0e}_b{iterations}"] = {
                "checker": list(check_implementation(sample, (q, l))),
                "diagnostics": diagnostics,
            }
            del q, l

    report = {
        "experiment": "E1641 truncated BD&C short secular schedules",
        "indices": list(indices),
        "tests": tests,
    }
    path = ROOT / "results/e1641_bdc_root_schedule.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
