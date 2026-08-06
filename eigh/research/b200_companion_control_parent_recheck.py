"""Clean parent-only recheck for the bitwise companion-control split."""

from __future__ import annotations

import json
import os
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import research.b200_companion_control_split as candidate
import research.b200_band32_dsm_pipeline as bench
from reference import check_implementation


RESULT_PATH = ROOT / "results/b200_companion_control_parent_recheck.json"


@torch.no_grad()
def main():
    candidate.assert_hash("parent_recheck_start")
    device = torch.cuda.current_device()
    if int(torch.cuda.current_stream(device).cuda_stream) != int(
        torch.cuda.default_stream(device).cuda_stream
    ):
        raise RuntimeError("not on default CUDA queue")
    props = torch.cuda.get_device_properties(device)
    foreign = bench.foreign_processes(str(props.uuid))
    if foreign:
        raise RuntimeError(f"assigned GPU is not exclusive: {foreign}")
    data = bench.matrix_for(candidate.DECLARED_SEED)
    production = candidate.parent(data, False)
    proposed = candidate.parent(data, True)
    torch.cuda.synchronize()
    checks = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, proposed),
    }
    del production, proposed
    timing = bench.strict_pairs(
        lambda: candidate.parent(data, False),
        lambda: candidate.parent(data, True),
        40,
        "parent_recheck",
    )
    result = {
        "experiment": "B200_companion_control_parent_recheck",
        "submission_sha256_before": candidate.EXPECTED_HASH,
        "submission_sha256_after": candidate.source_hash(),
        "submission_modified": False,
        "device": {
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "logical_index": device,
            "name": props.name,
            "uuid": str(props.uuid),
            "default_queue_verified": True,
        },
        "foreign_gpu_processes_before": foreign,
        "checks": checks,
        "parent_timing": timing,
        "halves": {
            "first20": {
                "paired_saving_median_ms": statistics.median(
                    timing["paired_savings_ms"][:20]
                ),
                "candidate_faster": sum(
                    value > 0.0 for value in timing["paired_savings_ms"][:20]
                ),
            },
            "last20": {
                "paired_saving_median_ms": statistics.median(
                    timing["paired_savings_ms"][20:]
                ),
                "candidate_faster": sum(
                    value > 0.0 for value in timing["paired_savings_ms"][20:]
                ),
            },
        },
        "gate": {
            "checks_pass": all(value[0] for value in checks.values()),
            "paired_reduction_at_least_half_percent": (
                timing["paired_reduction_fraction"] >= 0.005
            ),
            "at_least_30_of_40_wins": timing["candidate_faster_pairs"] >= 30,
            "independent_median_positive": (
                timing["production_median_ms"]
                > timing["candidate_median_ms"]
            ),
        },
    }
    result["gate"]["passed"] = all(result["gate"].values())
    candidate.assert_hash("parent_recheck_finish")
    RESULT_PATH.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
