"""E1643: full exact31 rational BD&C and root convergence distribution."""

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
    q, l, diagnostics = bdc_reference(
        band,
        block=64,
        relative_svd_threshold=3.0e-3,
        secular_iterations=12,
        secular_method="rational",
        collect_rational_iterations=True,
    )
    report = {
        "experiment": "E1643 full exact31 rational BD&C",
        "checker": list(check_implementation(band, (q, l))),
        "diagnostics": diagnostics,
    }
    path = ROOT / "results/e1643_bdc_rational_exact31.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
