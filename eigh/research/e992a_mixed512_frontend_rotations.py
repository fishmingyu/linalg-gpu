"""Four mixed512 rotations for E992a's stable counting frontend."""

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
import research.e992a_mixed512_frontend_fusion as experiment


OUTPUT = ROOT / "results/e992a_mixed512_frontend_rotations_74d6b9f3.json"


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != experiment.EXPECTED_SHA:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for index in range(4):
        seed = benchmark_input_seed(770001, index=index)
        data = generate_input(640, 512, 2, seed, "mixed")
        route_flags, stats = experiment.sub._e154_fused_n512_route(data)
        if not (route_flags & 2):
            raise RuntimeError(f"seed {seed}: unexpected route {route_flags}")
        baseline_front = experiment.baseline_frontend(data, stats)
        candidate_front = experiment.candidate_frontend(data, stats)
        frontend_bitwise = bool(
            torch.equal(baseline_front[0], candidate_front[0])
            and torch.equal(baseline_front[1], candidate_front[1])
            and torch.equal(baseline_front[2], candidate_front[2])
        )
        baseline = experiment.baseline_scheduler(data, stats)
        candidate = experiment.candidate_scheduler(data, stats)
        scheduler_bitwise = bool(
            torch.equal(baseline[0], candidate[0])
            and torch.equal(baseline[1], candidate[1])
        )
        checker = check_implementation(data, candidate)
        custom_checker = check_implementation(
            data,
            experiment.call_custom_with_scheduler(
                data, experiment.candidate_scheduler
            ),
        )
        row = {
            "index": index,
            "seed": seed,
            "counts": baseline_front[2].cpu().tolist(),
            "frontend_bitwise": frontend_bitwise,
            "scheduler_bitwise": scheduler_bitwise,
            "scheduler_checker": list(checker),
            "custom_checker": list(custom_checker),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
        del data, stats, baseline_front, candidate_front, baseline, candidate
    result = {
        "experiment": "E992a mixed512 frontend four rotations",
        "source_sha256": digest,
        "all_frontend_bitwise": all(row["frontend_bitwise"] for row in rows),
        "all_scheduler_bitwise": all(row["scheduler_bitwise"] for row in rows),
        "all_scheduler_pass": all(row["scheduler_checker"][0] for row in rows),
        "all_custom_pass": all(row["custom_checker"][0] for row in rows),
        "rows": rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
