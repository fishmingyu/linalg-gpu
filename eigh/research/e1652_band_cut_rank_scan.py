"""E1652: scan separator ranks for alternative direct-band partitions."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1633_direct_band_oracle import prepare_band, route_masks


@torch.no_grad()
def main():
    data = generate_input(60, 1024, 2, benchmark_input_seed(770002), "mixed")
    _, _, _, exact = route_masks(data)
    exact_data = data[exact].contiguous()
    _, dense_input, _, band, _ = prepare_band(exact_data)
    dense_count = dense_input.shape[0]

    cuts = list(range(64, 961, 16))
    rows = []
    for cut in cuts:
        width = 63
        coupling = band[:, cut - width : cut, cut : cut + width]
        singular = torch.linalg.svdvals(coupling)
        relative = singular / singular[:, :1].clamp_min(1.0e-30)
        row = {"cut": cut}
        for threshold in (1.0e-2, 3.0e-3, 1.0e-3):
            ranks = (relative >= threshold).sum(dim=1)
            row[f"rank_{threshold:.0e}"] = {
                "all_min": int(ranks.min()),
                "all_median": float(ranks.float().median()),
                "all_max": int(ranks.max()),
                "dense_min": int(ranks[:dense_count].min()),
                "dense_median": float(ranks[:dense_count].float().median()),
                "dense_max": int(ranks[:dense_count].max()),
                "native_min": int(ranks[dense_count:].min()),
                "native_median": float(ranks[dense_count:].float().median()),
                "native_max": int(ranks[dense_count:].max()),
            }
        rows.append(row)

    summaries = {}
    for threshold in (1.0e-2, 3.0e-3, 1.0e-3):
        key = f"rank_{threshold:.0e}"
        best = min(rows, key=lambda row: (row[key]["dense_max"], row[key]["dense_median"]))
        balanced = [row for row in rows if 384 <= row["cut"] <= 640]
        best_balanced = min(
            balanced,
            key=lambda row: (row[key]["dense_max"], row[key]["dense_median"]),
        )
        summaries[key] = {
            "best_any_cut": best,
            "best_balanced_cut": best_balanced,
            "minimum_dense_max_over_all_cuts": min(
                row[key]["dense_max"] for row in rows
            ),
            "minimum_dense_median_over_all_cuts": min(
                row[key]["dense_median"] for row in rows
            ),
        }

    report = {
        "experiment": "E1652 alternative band separator rank scan",
        "shape": list(band.shape),
        "dense_count": dense_count,
        "native_count": band.shape[0] - dense_count,
        "cut_stride": 16,
        "summaries": summaries,
        "rows": rows,
    }
    path = ROOT / "results/e1652_band_cut_rank_scan.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"summaries": summaries}, indent=2), flush=True)


if __name__ == "__main__":
    main()
