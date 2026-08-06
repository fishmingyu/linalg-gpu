"""E937: current E931 nested phase profile for dense2048."""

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
import research.e922_dense2048_current_profile as profile
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "15afe4dadd11305f1b8de0279bc45fa83338b59159319a7d557ebf5049ebb14e"


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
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
    profile.NAMES = profile.NAMES + (
        "_e931_fused_n2048_lanczos3",
        "_large_recursive_orthogonalize",
        "_rankdef_householder_complement",
        "_guard_large_output",
    )
    data = generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )
    sub.custom_kernel(data)
    torch.cuda.synchronize()
    samples = [elapsed(lambda: sub.custom_kernel(data)) for _ in range(13)]
    nested = profile.nested(data)
    result = {
        "experiment": "E937 E931 dense2048 current nested profile",
        "submission_sha256": digest,
        "parent_samples_ms": samples,
        "parent_median_ms": statistics.median(samples),
        "parent_checker": list(check_implementation(data, sub.custom_kernel(data))),
        "nested": nested,
    }
    path = ROOT / f"results/e937_dense2048_current_profile_{digest[:8]}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
