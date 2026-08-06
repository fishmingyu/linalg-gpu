"""E950: diagnose E945 integrated dense512 timing and fallback behavior."""

from __future__ import annotations

from contextlib import contextmanager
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


EXPECTED_HASH = "cd7acfe3e4a924778ea94ffa7812fac6d10925b195c866a41db13487594f96ca"
OUTPUT = ROOT / "results/e950_integrated_n8_bimodal_cd7acfe3.json"
ORIGINAL_LOCAL = sub._e945_n8_eigh
ORIGINAL_EIGH = torch.linalg.eigh


def system_local(matrix):
    values, vectors = ORIGINAL_EIGH(matrix)
    return vectors, values


@contextmanager
def mode(candidate: bool, calls=None):
    sub._e945_n8_eigh = ORIGINAL_LOCAL if candidate else system_local

    def audited(matrix, *args, **kwargs):
        if calls is not None:
            calls.append(list(matrix.shape))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    torch.linalg.eigh = audited
    try:
        yield
    finally:
        sub._e945_n8_eigh = ORIGINAL_LOCAL
        torch.linalg.eigh = ORIGINAL_EIGH


def solve(data, candidate, calls=None):
    with mode(candidate, calls):
        return sub.custom_kernel(data)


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
    data = generate_input(
        640, 512, 2, benchmark_input_seed(1029), "dense"
    )
    solve(data, False)
    solve(data, True)
    torch.cuda.synchronize()
    samples = {"baseline": [], "candidate": []}
    call_rows = []
    savings = []
    for pair in range(32):
        order = (False, True) if not (pair & 1) else (True, False)
        local = {}
        local_calls = {}
        for candidate in order:
            name = "candidate" if candidate else "baseline"
            calls = []
            local[name] = elapsed(
                lambda c=candidate, record=calls: solve(data, c, record)
            )
            local_calls[name] = calls
            samples[name].append(local[name])
        savings.append(local["baseline"] - local["candidate"])
        call_rows.append(local_calls)
    output = solve(data, True)
    torch.cuda.synchronize()
    result = {
        "experiment": "E950 integrated n8 bimodal diagnosis",
        "submission_sha256": digest,
        "checker": list(check_implementation(data, output)),
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "calls": call_rows,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
