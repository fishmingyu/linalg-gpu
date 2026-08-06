"""E801: parent A/B for the allocation-free clustered polar correction."""

from __future__ import annotations

import contextlib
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
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "4cab13114631863ef7998bdc95fe31577b4d38b8125b9ecf223bf0af8ace05a7"
OUTPUT = ROOT / "results/e801_clustered_newton_parent_ab.json"
NEWTON = sub._clustered_final_newton
CASES = {
    "clustered512": (640, 512, 0, 770004, "clustered"),
    "mixed512": (640, 512, 2, 770001, "mixed"),
}


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def old_newton(vectors):
    batch, n, _ = vectors.shape
    eye = torch.eye(n, device=vectors.device).expand(batch, -1, -1)
    return 0.5 * vectors @ (3.0 * eye - vectors.mT @ vectors)


@contextlib.contextmanager
def patched(candidate: bool):
    sub._clustered_final_newton = NEWTON if candidate else old_newton
    try:
        yield
    finally:
        sub._clustered_final_newton = NEWTON


@torch.no_grad()
def call(data, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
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
def main() -> None:
    if source_hash() != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {source_hash()}")
    rows = {}
    for name, (batch, n, cond, seed, case) in CASES.items():
        data = generate_input(batch, n, cond, benchmark_input_seed(seed), case)
        old_output = call(data, False)
        new_output = call(data, True)
        call(data, False); call(data, True); call(data, True); call(data, False)
        torch.cuda.synchronize()
        old_samples, new_samples, savings = [], [], []
        for index in range(16):
            order = ((False, False), (True, True))
            if index & 1:
                order = tuple(reversed(order))
            pair = {}
            for label, candidate in order:
                pair[label] = elapsed(lambda c=candidate: call(data, c))
            old_samples.append(pair[False])
            new_samples.append(pair[True])
            savings.append(pair[False] - pair[True])
        row = {
            "old_checker": list(check_implementation(data, old_output)),
            "new_checker": list(check_implementation(data, new_output)),
            "vectors_bitwise": bool(torch.equal(old_output[0], new_output[0])),
            "values_bitwise": bool(torch.equal(old_output[1], new_output[1])),
            "old_median_ms": statistics.median(old_samples),
            "new_median_ms": statistics.median(new_samples),
            "paired_saving_median_ms": statistics.median(savings),
            "new_wins": sum(value > 0 for value in savings),
            "old_samples_ms": old_samples,
            "new_samples_ms": new_samples,
            "paired_savings_ms": savings,
        }
        rows[name] = row
        print(name, json.dumps(row, sort_keys=True), flush=True)
    result = {
        "experiment": "E801 clustered final Newton parent A/B",
        "submission_sha256": EXPECTED_HASH,
        "rows": rows,
        "submission_sha256_at_finish": source_hash(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
