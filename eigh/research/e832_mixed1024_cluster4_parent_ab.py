"""E832: production-path cluster4 Gram/T32 parent A/B and rotations."""

from __future__ import annotations

import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation
from research import e831_mixed1024_cluster_gram_inplace_audit as audit
from research import e829_mixed1024_hybrid_cluster_gram as helper
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results/e832_mixed1024_cluster4_parent_ab.json"
SELECTED = frozenset(range(31))


@torch.no_grad()
def parent(matrix, candidate):
    with audit.patched(SELECTED if candidate else set()):
        return sub.custom_kernel(matrix)


def elapsed(function):
    clear_l2_cache(); begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs=16):
    for _ in range(20):
        old(); new()
    a, b, savings, raw = [], [], [], []
    for index in range(pairs):
        values = [elapsed(old), elapsed(new), elapsed(new), elapsed(old)]
        old_value = 0.5 * (values[0] + values[3])
        new_value = 0.5 * (values[1] + values[2])
        a.append(old_value); b.append(new_value); savings.append(old_value - new_value); raw.append(values)
        print(index, values, savings[-1], flush=True)
    return {"old_median_ms": statistics.median(a), "new_median_ms": statistics.median(b),
            "paired_saving_median_ms": statistics.median(savings),
            "new_wins": sum(value > 0 for value in savings), "abba_raw_ms": raw,
            "old_samples_ms": a, "new_samples_ms": b, "paired_savings_ms": savings}


@torch.no_grad()
def main():
    if helper.source_hash() != helper.EXPECTED_HASH: raise RuntimeError(helper.source_hash())
    if int(torch.cuda.current_stream().cuda_stream) != int(torch.cuda.default_stream().cuda_stream): raise RuntimeError("default stream required")
    matrix = helper.matrix_for(); exact = helper.exact_input(matrix)
    baseline_exact = audit.exact_call(exact, set()); candidate_exact = audit.exact_call(exact, SELECTED)
    exact_checker = list(check_implementation(exact, candidate_exact))
    exact_timing = paired(lambda: audit.exact_call(exact, set()), lambda: audit.exact_call(exact, SELECTED)) if exact_checker[0] else None
    parent_output = parent(matrix, True)
    parent_checker = list(check_implementation(matrix, parent_output))
    parent_timing = paired(lambda: parent(matrix, False), lambda: parent(matrix, True)) if parent_checker[0] and exact_timing and exact_timing["paired_saving_median_ms"] >= 1.0 else None
    rotations = []
    if parent_timing is not None and parent_timing["paired_saving_median_ms"] >= 1.0:
        for rotation in (17,5907,99173,20260703,271828,314159):
            local = helper.matrix_for(rotation); checker = list(check_implementation(local, parent(local, True)))
            rotations.append({"rotation": rotation, "checker": checker}); print(rotations[-1], flush=True)
            if not checker[0]: break
    result = {"experiment": "E832 mixed1024 production-path cluster4 Gram parent A/B",
              "submission_sha256": helper.EXPECTED_HASH,
              "exact_output_bitwise": [bool(torch.equal(a,b)) for a,b in zip(baseline_exact,candidate_exact)],
              "exact_checker": exact_checker, "exact_timing": exact_timing,
              "parent_checker": parent_checker, "parent_timing": parent_timing, "rotations": rotations,
              "submission_sha256_at_finish": helper.source_hash(), "submission_modified": False}
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n"); print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
