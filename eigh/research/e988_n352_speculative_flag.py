"""E988: hide n352's probe flag round-trip behind its default-queue fast DAG."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input


EXPECTED_HASH = "bad6f6e3da4ff4d71bbcea4aaf3063f695f78b45429f917bfb1194ecec34e1d4"
OUTPUT = ROOT / "results/e988_n352_speculative_flag_bad6f6e3.json"


@torch.no_grad()
def candidate(data: torch.Tensor):
    lanczos_stats, dense_flags = sub._e133_n352_probe(data)
    try:
        fast = sub._e202_small_n352_eigh(data, lanczos_stats=lanczos_stats)
    except torch.linalg.LinAlgError:
        fast = None
    if bool(dense_flags.all().item()) and fast is not None:
        return fast
    values, vectors = torch.linalg.eigh(data)
    return vectors, values


def elapsed(function):
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    data = generate_input(40, 352, 1, 42, "dense")
    production = sub.custom_kernel(data)
    speculative = candidate(data)
    equality = {
        "vectors_max_abs": float((production[0] - speculative[0]).abs().amax()),
        "values_max_abs": float((production[1] - speculative[1]).abs().amax()),
        "checker": list(check_implementation(data, speculative)),
    }
    functions = {
        "production": lambda: sub.custom_kernel(data),
        "candidate": lambda: candidate(data),
    }
    for function in functions.values():
        function()
    torch.cuda.synchronize()
    samples = {name: [] for name in functions}
    savings = []
    for repeat in range(64):
        order = tuple(functions) if repeat % 2 == 0 else tuple(reversed(functions))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["production"] - row["candidate"])
    # The discarded route must remain correct even though it now executes the
    # fast candidate before selecting the exact output.
    stress = generate_input(40, 352, 0, 17, "rankdef")
    stress_output = candidate(stress)
    result = {
        "experiment": "E988 n352 speculative flag",
        "submission_sha256": digest,
        "equality": equality,
        "stress_checker": list(check_implementation(stress, stress_output)),
        "timing": {
            "production_median_ms": statistics.median(samples["production"]),
            "candidate_median_ms": statistics.median(samples["candidate"]),
            "paired_saving_median_ms": statistics.median(savings),
            "wins": sum(value > 0 for value in savings),
            "pairs": len(savings),
            "samples_ms": samples,
            "paired_savings_ms": savings,
        },
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
