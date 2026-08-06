"""E1639: validate truncated FP64 BD&C on the complete mixed1024 exact wave."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks
from research.e1638_bdc_secular_reference import EXPECTED_HASH, bdc_reference


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")

    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    _, _, _, band, _ = prepare_band(exact_data)

    tests = {}
    # 1e-2 is the performance target.  3e-3 is the ready fallback if the
    # complete wave exposes a profile with insufficient reconstruction margin.
    for threshold in (1.0e-2, 3.0e-3):
        vectors, values, diagnostics = bdc_reference(
            band, block=64, relative_svd_threshold=threshold
        )
        aggregate = list(check_implementation(band, (vectors, values)))
        per_matrix = []
        for index in range(band.shape[0]):
            passed, message = check_implementation(
                band[index : index + 1],
                (vectors[index : index + 1], values[index : index + 1]),
            )
            per_matrix.append(
                {"index": index, "passed": bool(passed), "message": message}
            )
        tests[f"trunc_{threshold:.0e}"] = {
            "shape": list(band.shape),
            "aggregate": aggregate,
            "all_individual_pass": all(item["passed"] for item in per_matrix),
            "diagnostics": diagnostics,
            "per_matrix": per_matrix,
        }
        del vectors, values

    report = {
        "experiment": "E1639 truncated BD&C complete mixed1024 exact31 reference",
        "submission_sha256": digest,
        "tests": tests,
    }
    path = ROOT / "results/e1639_bdc_exact31_reference.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
