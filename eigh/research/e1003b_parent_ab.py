"""Direct E1002a native-mm4 versus E1003b epilogue-mm4 parent A/B."""

from __future__ import annotations

import json
from pathlib import Path
import statistics
import time

import torch

from reference import check_implementation
from research import e1003b_mm4_pointwise_fusion as exp
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e1003b_parent_ab_e33fa851.json"


def elapsed(data, variant):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output, exact = exp.parent_call(data, variant)
    torch.cuda.synchronize()
    duration = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return duration, exact


@torch.no_grad()
def main():
    observed = exp.digest()
    if observed != exp.EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    data = exp.base.matrix_for()
    checks = {}
    for variant in ("native", "epilogue_scaled"):
        output, exact = exp.parent_call(data, variant)
        checks[variant] = {
            "checker": list(check_implementation(data, output)),
            "exact_n2048": exact,
        }
        del output
    for variant in (
        "native", "epilogue_scaled", "epilogue_scaled", "native"
    ):
        output, _ = exp.parent_call(data, variant)
        del output
    torch.cuda.synchronize()
    samples = {"native": [], "epilogue_scaled": []}
    savings = []
    fallback = []
    for pair in range(20):
        order = ("native", "epilogue_scaled")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for variant in order:
            row[variant], exact = elapsed(data, variant)
            samples[variant].append(row[variant])
            if variant == "epilogue_scaled":
                fallback.append(exact["rows"])
        savings.append(row["native"] - row["epilogue_scaled"])
    result = {
        "experiment": "E1003b parent A/B",
        "source_sha256": observed,
        "default_queue_only": True,
        "checks": checks,
        "timing": {
            "pairs": 20,
            "native_mm4_median_ms": statistics.median(samples["native"]),
            "epilogue_mm4_median_ms": statistics.median(
                samples["epilogue_scaled"]
            ),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "candidate_fallback_rows": fallback,
            "samples_ms": samples,
            "paired_savings_ms": savings,
        },
    }
    result["decision"] = "PROMOTE_RESEARCH" if (
        result["timing"]["paired_saving_median_ms"] > 0
        and result["timing"]["wins"] >= 15
        and not any(fallback)
        and checks["epilogue_scaled"]["checker"][0]
    ) else "NO_GO_PARENT"
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
