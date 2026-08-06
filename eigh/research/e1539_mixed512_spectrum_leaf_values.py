"""E1539: reuse spectrum n256 leaf eigenvalues after the final vector Newton.

The production post stage recomputes all 512 Rayleigh diagonals with A@Q even
though both projected leaf solves already returned eigenvalues.  Screen direct
leaf-value reuse on the complete parent and rotated mixed batches.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5937e84762448b4b69e7856bcfcdc36b97740175df34df44f88866b9504e9d2b"
OUTPUT = ROOT / "results/e1539_mixed512_spectrum_leaf_values.json"
ORIGINAL = sub._e484_mixed_spectrum_post


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(state, leaf_values, leaf_vectors):
    data, low, high = state
    batch, n, _ = data.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        vectors = torch.cat(
            (low @ leaf_vectors[:batch], high @ leaf_vectors[batch:]), dim=-1
        )
        torch.set_float32_matmul_precision("highest")
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        values = torch.cat((leaf_values[:batch], leaf_values[batch:]), dim=-1)
        values, order = values.sort(dim=1)
        vectors = vectors.gather(2, order[:, None, :].expand(-1, n, -1))
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(enabled):
    sub._e484_mixed_spectrum_post = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_post = ORIGINAL


@torch.no_grad()
def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


def paired(data, pairs=40):
    for _ in range(4):
        parent(data, False); parent(data, True)
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = (False, True) if index % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); parent(data, enabled); end.record(); end.synchronize()
            local[enabled] = float(begin.elapsed_time(end))
        base.append(local[False]); trial.append(local[True]); savings.append(local[False] - local[True])
    return {
        "base_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    audits = []
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
        data = mixed(rotation)
        base = parent(data, False)
        trial = parent(data, True)
        torch.cuda.synchronize()
        row = {
            "rotation": rotation,
            "base_checker": list(check_implementation(data, base)),
            "candidate_checker": list(check_implementation(data, trial)),
            "q_max_abs": float((base[0] - trial[0]).abs().amax()),
            "l_max_abs": float((base[1] - trial[1]).abs().amax()),
        }
        audits.append(row)
        print(row, flush=True)
        if not row["candidate_checker"][0]:
            break
    timing = paired(mixed()) if len(audits) == 10 and all(row["candidate_checker"][0] for row in audits) else None
    result = {
        "experiment": "E1539 mixed512 spectrum leaf eigenvalue reuse",
        "submission_sha256": EXPECTED,
        "audits": audits,
        "parent_timing": timing,
        "decision": "PROMOTION_CANDIDATE" if timing and timing["paired_saving_median_ms"] >= 0.1 else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
