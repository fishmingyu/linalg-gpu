"""E1209: same-process integrated A/B against the frozen E1194 source."""

import hashlib
import importlib.util
import json
from pathlib import Path

import torch

import submission as candidate
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
BASE_SHA = "2ebe7feef61aa23885a7a45d19c4a285a01c1c61d67ad5dea816ad910783b25b"
CANDIDATE_SHA = "c35d159105590cc52f146925e1d69dfaf2388ad356838366dbd598230da41c76"
OUTPUT = ROOT / "results/e1209_integrated_mixed1024_ab.json"


def load_baseline():
    path = ROOT / "research/baselines/e1194/submission.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != BASE_SHA:
        raise RuntimeError("E1194 archive drift")
    spec = importlib.util.spec_from_file_location("e1194_frozen_submission", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@torch.no_grad()
def main():
    observed = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if observed != CANDIDATE_SHA:
        raise RuntimeError(observed)
    baseline = load_baseline()
    data = generate_input(
        60, 1024, 2, benchmark_input_seed(770002), "mixed"
    )
    old_output = baseline.custom_kernel(data)
    new_output = candidate.custom_kernel(data)
    checks = {
        "baseline": list(check_implementation(data, old_output)),
        "candidate": list(check_implementation(data, new_output)),
    }
    del old_output, new_output
    timing = paired(
        lambda: baseline.custom_kernel(data),
        lambda: candidate.custom_kernel(data),
        40,
    )
    result = {
        "experiment": "E1209 integrated mixed1024 A/B vs E1194",
        "baseline_sha256": BASE_SHA,
        "candidate_sha256": CANDIDATE_SHA,
        "checks": checks,
        "timing": timing,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
