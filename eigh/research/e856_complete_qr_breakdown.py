"""E856 isolated active320 complete-QR kernel breakdown (read-only)."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from research import e856_dense512_hard_profile as base


OUTPUT = ROOT / "results/e856_complete_qr_breakdown_d7692a21.json"
sub = base.sub


@torch.no_grad()
def main():
    start = base.environment("qr_breakdown_start")
    data = base.make_data()
    basis = data @ data[:, :, :320]
    basis = sub.normalize_columns_(basis)
    for _ in range(3):
        output = sub.mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        del output
    torch.cuda.synchronize()

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = sub.mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        torch.cuda.synchronize()

    ordered = []
    aggregate = defaultdict(lambda: [0, 0.0])
    for event in prof.events():
        if "cuda" not in str(event.device_type).lower():
            continue
        milliseconds = float(event.device_time_total) / 1000.0
        ordered.append({"name": event.name, "device_time_ms": milliseconds})
        aggregate[event.name][0] += 1
        aggregate[event.name][1] += milliseconds
    aggregates = [
        {"name": name, "count": values[0], "device_time_ms": values[1]}
        for name, values in aggregate.items()
    ]
    aggregates.sort(key=lambda row: row["device_time_ms"], reverse=True)

    panel_names = {
        "dense_active320_p0_96",
        "dense_active320_p1_96",
        "dense_active320_p2_128",
    }
    t_names = {"qr2_gau_t96", "qr2_gau_t128"}
    panel_ms = sum(
        row["device_time_ms"] for row in ordered if row["name"] in panel_names
    )
    t_ms = sum(
        row["device_time_ms"] for row in ordered if row["name"] in t_names
    )
    total_device_ms = sum(row["device_time_ms"] for row in ordered)
    result = {
        "experiment": "E856 active320 complete QR isolated breakdown",
        "source_sha256": base.EXPECTED_HASH,
        "environment": start,
        "shape": list(basis.shape),
        "output_shape": list(output.shape),
        "ordered_cuda_events": ordered,
        "aggregate_cuda_events": aggregates,
        "totals_ms": {
            "all_cuda_events": total_device_ms,
            "three_serial_panels": panel_ms,
            "three_triangular_builders": t_ms,
            "everything_except_panels_and_t": total_device_ms - panel_ms - t_ms,
        },
        "static_schedule": {
            "panels": "three globally ordered panels; panel j+1 consumes the trailing update produced after panel j",
            "batch": 640,
            "sm_count": start["sm_count"],
            "single_cta_panel_waves": 5,
            "useful_wave_equivalent_per_panel": 640 / start["sm_count"],
            "maximum_panel_tail_hole_fraction": 1.0 - (640 / start["sm_count"]) / 5.0,
            "maximum_three_panel_tail_hole_saving_ms": panel_ms
            * (1.0 - (640 / start["sm_count"]) / 5.0),
            "note": "cluster-splitting preserves total per-matrix work and shared footprint at this saturated batch; cross-panel overlap also requires fusing the dependent Gram/T/trailing GEMMs",
        },
        "submission_modified": False,
        "environment_finish": base.environment("qr_breakdown_finish"),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["totals_ms"], indent=2), flush=True)
    print(json.dumps(result["static_schedule"], indent=2), flush=True)


if __name__ == "__main__":
    main()
