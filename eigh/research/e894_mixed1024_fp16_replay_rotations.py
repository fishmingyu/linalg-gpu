"""E894: rotation/fallback gate for E893's four-warp FP16 replay."""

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
from research import e892_mixed1024_fp16_replay as candidate


EXPECTED_HASH = "c2a2cdf3822a372b0a3fcbf5565ae0314768d371eea03f1ce195ee1913548896"
ROTATIONS = (None, 17, 5907, 99173, 20260703, 271828, 314159)
OUTPUT = ROOT / "results/e894_mixed1024_fp16_replay_rotations_c2a2cdf3.json"
EXPERIMENT = "E894 mixed1024 FP16 replay rotation gate"


def matrix(rotation):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


@torch.no_grad()
def audited(data: torch.Tensor, enabled: bool):
    original = torch.linalg.eigh
    calls = []

    def traced(value, *args, **kwargs):
        calls.append(list(value.shape))
        return original(value, *args, **kwargs)

    torch.linalg.eigh = traced
    try:
        with candidate.patched(enabled):
            output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        torch.linalg.eigh = original
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "eigh_shapes": calls,
        "full_n1024_rows": sum(
            shape[0] for shape in calls if shape[-2:] == [1024, 1024]
        ),
    }


@torch.no_grad()
def main() -> None:
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {observed}")
    candidate.REPLAY_WARPS = 4
    rows = []
    for rotation in ROTATIONS:
        data = matrix(rotation)
        production = audited(data, False)
        proposed = audited(data, True)
        row = {
            "rotation": rotation,
            "production": production,
            "candidate": proposed,
            "fallback_parity": (
                production["full_n1024_rows"] == proposed["full_n1024_rows"]
            ),
        }
        row["pass"] = bool(
            proposed["checker"][0]
            and proposed["finite"]
            and row["fallback_parity"]
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    result = {
        "experiment": EXPERIMENT,
        "submission_sha256": observed,
        "replay_warps": candidate.REPLAY_WARPS,
        "rows": rows,
        "all_pass": all(row["pass"] for row in rows),
        "decision": "PASS" if all(row["pass"] for row in rows) else "CLOSE",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
