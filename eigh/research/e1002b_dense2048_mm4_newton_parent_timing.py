"""E1002b: paired parent timing of both mm4 arms versus original CQR."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import research.e1002b_dense2048_mm4_broad_audit as base
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e1002b_dense2048_parent_timing_e33fa851.json"


@torch.no_grad()
def call(data: torch.Tensor, arm: str):
    exact = {"calls": 0, "rows": 0}
    original_eigh = torch.linalg.eigh

    def counted(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return original_eigh(value, *args, **kwargs)

    torch.linalg.eigh = counted
    try:
        with base.arm_patch(arm):
            output = base.sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh
    return output, exact


def elapsed(data, arm):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output, exact = call(data, arm)
    torch.cuda.synchronize()
    duration = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return duration, exact


@torch.no_grad()
def paired(data, candidate, pairs=24):
    for arm in ("original_cqr", candidate, candidate, "original_cqr"):
        output, _ = call(data, arm)
        del output
    torch.cuda.synchronize()
    samples = {"original_cqr": [], candidate: []}
    exact_rows = {"original_cqr": [], candidate: []}
    savings = []
    for pair in range(pairs):
        order = ("original_cqr", candidate)
        if pair & 1:
            order = tuple(reversed(order))
        local = {}
        for arm in order:
            duration, exact = elapsed(data, arm)
            local[arm] = duration
            samples[arm].append(duration)
            exact_rows[arm].append(exact["rows"])
        savings.append(local["original_cqr"] - local[candidate])
    return {
        "candidate": candidate,
        "pairs": pairs,
        "median_ms": {
            arm: statistics.median(values) for arm, values in samples.items()
        },
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0 for value in savings),
        "exact_fallback_rows": exact_rows,
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "gate_ms": 0.65,
        "decision": (
            "PASS" if statistics.median(savings) >= 0.65
            and sum(value > 0 for value in savings) >= 20
            and not any(exact_rows[candidate])
            else "FAIL"
        ),
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256(Path(base.sub.__file__).read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"frozen source drift: {digest}")
    data = base.matrix_for()
    result = {
        "experiment": "E1002b mm4 arms parent timing",
        "source_sha256": digest,
        "comparisons": {
            candidate: paired(data, candidate, 24)
            for candidate in ("mm4", "mm4_newton")
        },
        "note": "Tightened compressed-orth threshold is a scalar comparison change and does not alter the actual-case DAG or timing.",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
