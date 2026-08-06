"""Rotation gate for E846's mixed512 lowrank direct-n192 candidate."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from eval import _combine
from reference import check_implementation, generate_input
from research import e845_mixed512_lowrank_direct192 as experiment
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e847_e846_mixed512_rotations.json"
ROTATIONS = (17, 5907, 99173, 20260703, 271828, 314159)


@torch.no_grad()
def main() -> None:
    observed = experiment.source_hash()
    if observed != experiment.EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    rows = []
    for rotation in ROTATIONS:
        declared = _combine(770001, rotation)
        data = generate_input(
            640,
            512,
            2,
            benchmark_input_seed(declared),
            "mixed",
        )
        output = experiment.parent(data, True)
        checker = list(check_implementation(data, output))
        row = {
            "rotation": rotation,
            "declared_seed": declared,
            "evaluator_seed": benchmark_input_seed(declared),
            "checker": checker,
            "finite": bool(
                torch.isfinite(output[0]).all()
                and torch.isfinite(output[1]).all()
            ),
        }
        rows.append(row)
        print(row, flush=True)
        if not checker[0] or not row["finite"]:
            break
    result = {
        "experiment": "E847 E846 mixed512 rotation gate",
        "source_hash": observed,
        "rows": rows,
        "passed": len(rows) == len(ROTATIONS)
        and all(row["checker"][0] and row["finite"] for row in rows),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
