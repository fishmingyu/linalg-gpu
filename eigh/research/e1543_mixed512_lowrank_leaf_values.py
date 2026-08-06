"""E1543: reuse direct-n192 leaf eigenvalues in lowrank positive384.

The current route discards both child value arrays, repairs the only root
boundary with a 32x32 RR solve, then forms a full 384x384 Rayleigh matrix and
does a second data-dependent top-16 repair.  Screen whether the child values
plus the authoritative boundary solve, or just Rayleigh diagonals, can delete
that dense tail without changing parent fallback behavior.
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
EXPECTED = "ff7382a771ac5cee038d9713a749da3686aadee5e679680510c73177159a5d33"
OUTPUT = ROOT / "results/e1543_mixed512_lowrank_leaf_values.json"
ORIGINAL = sub._e212_mixed_positive384_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data, mode):
    batch = data.shape[0]
    root_basis, children = sub._e212_mixed_lowrank_root_split(data)
    child_vectors, child_values = sub._e842_direct_n192_eigh(children)
    vectors = torch.empty_like(root_basis)
    torch.bmm(root_basis[:, :, :192], child_vectors[:batch], out=vectors[:, :, :192])
    torch.bmm(root_basis[:, :, 192:], child_vectors[batch:], out=vectors[:, :, 192:])
    root_window = vectors[:, :, 176:208]
    rotation, local_values = sub._e951_n32_eigh(root_window.mT @ data @ root_window)
    vectors[:, :, 176:208] = root_window @ rotation
    if mode == "leaf":
        values = torch.cat((child_values[:batch], child_values[batch:]), dim=1)
        values[:, 176:208] = local_values
    elif mode == "diagonal":
        values = (vectors * (data @ vectors)).sum(dim=1)
    else:
        raise ValueError(mode)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values


@contextmanager
def patched(mode):
    sub._e212_mixed_positive384_eigh = ORIGINAL if mode == "base" else lambda data: candidate(data, mode)
    try:
        yield
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL


@torch.no_grad()
def parent(data, mode, calls=None):
    original_eigh = torch.linalg.eigh
    if calls is not None:
        def tracked(matrix, *args, **kwargs):
            calls.append(list(matrix.shape))
            return original_eigh(matrix, *args, **kwargs)
        torch.linalg.eigh = tracked
    try:
        with patched(mode):
            return sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh


def mixed(rotation=None):
    declared = 770001 if rotation is None else _combine(770001, rotation)
    return generate_input(640, 512, 2, benchmark_input_seed(declared), "mixed")


def paired(data, mode, pairs=36):
    for _ in range(4):
        parent(data, "base"); parent(data, mode)
    torch.cuda.synchronize()
    base, trial, savings = [], [], []
    for index in range(pairs):
        order = ("base", mode) if index % 2 == 0 else (mode, "base")
        local = {}
        for selected in order:
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record(); parent(data, selected); end.record(); end.synchronize()
            local[selected] = float(begin.elapsed_time(end))
        base.append(local["base"]); trial.append(local[mode]); savings.append(local["base"] - local[mode])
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
    public = mixed()
    base_calls = []
    base_output = parent(public, "base", base_calls)
    torch.cuda.synchronize()
    result = {
        "experiment": "E1543 mixed512 lowrank direct-leaf value reuse",
        "submission_sha256": EXPECTED,
        "base_checker": list(check_implementation(public, base_output)),
        "base_exact_calls": base_calls,
        "modes": {},
    }
    for mode in ("leaf", "diagonal"):
        audits = []
        for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159):
            data = public if rotation is None else mixed(rotation)
            calls = []
            output = parent(data, mode, calls)
            torch.cuda.synchronize()
            row = {
                "rotation": rotation,
                "checker": list(check_implementation(data, output)),
                "exact_calls": calls,
            }
            audits.append(row)
            print(mode, row, flush=True)
            if not row["checker"][0]:
                break
        same_public_fallback = bool(audits and audits[0]["exact_calls"] == base_calls)
        timing = paired(public, mode) if len(audits) == 10 and all(row["checker"][0] for row in audits) and same_public_fallback else None
        result["modes"][mode] = {"audits": audits, "same_public_fallback": same_public_fallback, "parent_timing": timing}
    result["submission_sha256_at_finish"] = digest()
    result["submission_modified"] = False
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
