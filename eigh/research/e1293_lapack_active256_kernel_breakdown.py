"""E1293 read-only CUDA-kernel breakdown of current LAPACK active256 QR."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "728c41c1daeea344677e8e7ecccfd9d183609b23b9a84500111d7c9c4d458d57"
OUTPUT = ROOT / "results/e1293_lapack_active256_kernel_breakdown.json"
ORIGINAL = sub._lapack_active256_complete


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def capture(data: torch.Tensor) -> torch.Tensor:
    values = []

    def wrapper(value):
        if not values:
            values.append(value.detach().clone())
        return ORIGINAL(value)

    sub._lapack_active256_complete = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._lapack_active256_complete = ORIGINAL
    if len(values) != 1:
        raise RuntimeError(f"capture count {len(values)}")
    return values[0]


@torch.no_grad()
def main() -> None:
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640,
        512,
        0,
        benchmark_input_seed(780001),
        "lapack_dense_even_spectrum",
    )
    stage_input = capture(data)
    for _ in range(4):
        output = ORIGINAL(stage_input)
        del output
    torch.cuda.synchronize()

    from torch.profiler import ProfilerActivity, profile

    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        output = ORIGINAL(stage_input)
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
        {"name": name, "count": row[0], "device_time_ms": row[1]}
        for name, row in aggregate.items()
    ]
    aggregates.sort(key=lambda row: row["device_time_ms"], reverse=True)
    panel_names = {
        "lapack_active256_p0_96",
        "lapack_active256_p1_96",
        "lapack_active256_p2_64",
    }
    t_names = {"qr2_gau_t96", "active352_qr_t64"}
    identity_names = {"e1233_lapack_thin_identity_kernel"}
    totals = {
        "all_cuda_events": sum(row["device_time_ms"] for row in ordered),
        "panels": sum(
            row["device_time_ms"] for row in ordered if row["name"] in panel_names
        ),
        "t_builders": sum(
            row["device_time_ms"] for row in ordered if row["name"] in t_names
        ),
        "identity": sum(
            row["device_time_ms"] for row in ordered if row["name"] in identity_names
        ),
    }
    totals["other"] = (
        totals["all_cuda_events"]
        - totals["panels"]
        - totals["t_builders"]
        - totals["identity"]
    )
    result = {
        "experiment": "E1293 current LAPACK active256 CUDA breakdown",
        "submission_sha256": EXPECTED,
        "stage_shape": list(stage_input.shape),
        "totals_ms": totals,
        "ordered_cuda_events": ordered,
        "aggregate_cuda_events": aggregates,
        "submission_modified": False,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(totals, indent=2), flush=True)
    print(json.dumps(aggregates[:20], indent=2), flush=True)
    del output


if __name__ == "__main__":
    main()
