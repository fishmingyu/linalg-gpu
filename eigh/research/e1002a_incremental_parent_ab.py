"""Direct E997e quintic6 versus E1002a minimax4 parent A/B.

Source-locked research only.  Default CUDA queue and synchronized wall clock;
no custom streams or CUDA events.
"""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import time

import torch

from reference import check_implementation
from research import e1002a_dense2048_minimax_invsqrt as exp
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1002a_incremental_parent_ab_e33fa851.json"


def elapsed(data: torch.Tensor, schedule: str):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output, exact = exp.call(data, schedule, audit=True)
    torch.cuda.synchronize()
    duration = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return duration, exact


@torch.no_grad()
def main() -> None:
    observed = exp.digest()
    if observed != exp.EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    data = exp.matrix_for()
    checks = {}
    for schedule in ("standard6", "minimax4"):
        output, exact = exp.call(data, schedule, audit=True)
        checks[schedule] = {
            "checker": list(check_implementation(data, output)),
            "exact_n2048": exact,
        }
        del output
    for schedule in ("standard6", "minimax4", "minimax4", "standard6"):
        output, _ = exp.call(data, schedule)
        del output
    torch.cuda.synchronize()
    samples = {"standard6": [], "minimax4": []}
    savings = []
    fallback = {"standard6": [], "minimax4": []}
    for pair in range(20):
        order = ("standard6", "minimax4")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for schedule in order:
            row[schedule], exact = elapsed(data, schedule)
            samples[schedule].append(row[schedule])
            fallback[schedule].append(exact["rows"])
        savings.append(row["standard6"] - row["minimax4"])
    result = {
        "experiment": "E1002a incremental parent A/B",
        "source_sha256": observed,
        "default_queue_only": True,
        "checks": checks,
        "timing": {
            "pairs": 20,
            "e997e_quintic6_median_ms": statistics.median(
                samples["standard6"]
            ),
            "e1002a_minimax4_median_ms": statistics.median(
                samples["minimax4"]
            ),
            "paired_incremental_saving_median_ms": statistics.median(
                savings
            ),
            "wins": sum(value > 0 for value in savings),
            "fallback_rows": fallback,
            "samples_ms": samples,
            "paired_savings_ms": savings,
        },
        "decision": "PROMOTE" if (
            statistics.median(savings) >= 0.3
            and sum(value > 0 for value in savings) >= 15
            and not any(fallback["minimax4"])
            and checks["minimax4"]["checker"][0]
        ) else "NO_GO",
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
