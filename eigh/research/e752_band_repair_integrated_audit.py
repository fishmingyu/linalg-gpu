"""Integrated stress audit for the E751 split-aggregate band repair."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research import e748_production_nondeterminism as e748


EXPECTED_HASH = "ff6dcebdb0654255317117e94afd2039f4e9e0e127ce358247ad476afb3c8744"
ROTATIONS = (17, 5907, 99173, 20260703, 20260704)
OUTPUT = ROOT / "results/e752_band_repair_integrated_audit.json"


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def check(data, output) -> dict:
    good, message = check_implementation(data, output)
    return {"passed": bool(good), "message": message}


@torch.no_grad()
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    if int(torch.cuda.current_stream().cuda_stream) != int(
        torch.cuda.default_stream().cuda_stream
    ):
        raise RuntimeError("default CUDA queue required")
    matrix, declared = e748.matrix_for_counterexample()
    result = {
        "experiment": "E752 integrated E751 band-repair race audit",
        "submission_sha256": EXPECTED_HASH,
        "counterexample_declared_seed": declared,
        "counterexample_repeats": [],
        "rotations": [],
    }
    for iteration in range(32):
        mode = e748.disturb(iteration)
        output = sub.custom_kernel(matrix)
        torch.cuda.synchronize()
        checked = check(matrix, output)
        result["counterexample_repeats"].append(
            {"iteration": iteration, "disturbance": mode, "checker": checked}
        )
        print("repeat", iteration, mode, checked["passed"], flush=True)
        del output
        if source_hash() != EXPECTED_HASH:
            raise RuntimeError("source drift")
    for rotation in ROTATIONS:
        rotated_declared = _combine(770001, rotation)
        data = generate_input(
            640,
            512,
            2,
            benchmark_input_seed(rotated_declared),
            "mixed",
        )
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
        checked = check(data, output)
        result["rotations"].append(
            {"rotation": rotation, "declared_seed": rotated_declared, "checker": checked}
        )
        print("rotation", rotation, checked["passed"], flush=True)
        del data, output
    result["repeat_passes"] = sum(
        row["checker"]["passed"] for row in result["counterexample_repeats"]
    )
    result["rotation_passes"] = sum(
        row["checker"]["passed"] for row in result["rotations"]
    )
    result["decision"] = (
        "PASS"
        if result["repeat_passes"] == 32 and result["rotation_passes"] == len(ROTATIONS)
        else "FAIL"
    )
    result["submission_sha256_at_finish"] = source_hash()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "repeat_passes": result["repeat_passes"],
        "rotation_passes": result["rotation_passes"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
