"""E1544: replace positive384 full Rayleigh with residual-norm top-k scores.

For orthonormal Q, the squared off-diagonal row norm of B=Q^T A Q is
||A q_i||^2 - (q_i^T A q_i)^2.  The route already needs A@Q for Rayleigh
diagonals.  Use that identity to select the same type of difficult columns,
then form only their 16x16 Rayleigh matrix from selected Q and A@Q columns.
This removes the dense 384x384 Q^T(AQ) product while retaining local repair.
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
OUTPUT = ROOT / "results/e1544_mixed512_lowrank_residual_scores.json"
ORIGINAL = sub._e212_mixed_positive384_eigh


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data):
    batch = data.shape[0]
    root_basis, children = sub._e212_mixed_lowrank_root_split(data)
    child_vectors, _ = sub._e842_direct_n192_eigh(children)
    vectors = torch.empty_like(root_basis)
    torch.bmm(root_basis[:, :, :192], child_vectors[:batch], out=vectors[:, :, :192])
    torch.bmm(root_basis[:, :, 192:], child_vectors[batch:], out=vectors[:, :, 192:])
    root_window = vectors[:, :, 176:208]
    rotation, _ = sub._e951_n32_eigh(root_window.mT @ data @ root_window)
    vectors[:, :, 176:208] = root_window @ rotation

    products = data @ vectors
    values = (vectors * products).sum(dim=1)
    residual = products - vectors * values[:, None, :]
    scores = residual.square().sum(dim=1)
    indices = scores.topk(16, dim=-1).indices
    gather = indices[:, None, :].expand(-1, 384, -1)
    selected = vectors.gather(2, gather)
    selected_products = products.gather(2, gather)
    local = selected.mT @ selected_products
    local = 0.5 * (local + local.mT)
    rotation, local_values = sub._e951_n16_eigh(local)
    vectors.scatter_(2, gather, selected @ rotation)
    values.scatter_(1, indices, local_values)
    values, order = values.sort(dim=1)
    vectors = vectors.gather(2, order[:, None, :].expand(-1, 384, -1))
    return vectors, values


@contextmanager
def patched(enabled):
    sub._e212_mixed_positive384_eigh = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e212_mixed_positive384_eigh = ORIGINAL


@torch.no_grad()
def parent(data, enabled, calls=None):
    original_eigh = torch.linalg.eigh
    if calls is not None:
        def tracked(matrix, *args, **kwargs):
            calls.append(list(matrix.shape))
            return original_eigh(matrix, *args, **kwargs)
        torch.linalg.eigh = tracked
    try:
        with patched(enabled):
            return sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = original_eigh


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
    public = mixed()
    for rotation in (None, 17, 5907, 99173, 20260703, 1, 2, 3, 271828, 314159, 42, 123, 999, 1729, 65537):
        data = public if rotation is None else mixed(rotation)
        base_calls, trial_calls = [], []
        base = parent(data, False, base_calls)
        trial = parent(data, True, trial_calls)
        torch.cuda.synchronize()
        row = {
            "rotation": rotation,
            "base_checker": list(check_implementation(data, base)),
            "candidate_checker": list(check_implementation(data, trial)),
            "base_exact_calls": base_calls,
            "candidate_exact_calls": trial_calls,
            "q_max_abs": float((base[0] - trial[0]).abs().amax()),
            "l_max_abs": float((base[1] - trial[1]).abs().amax()),
        }
        audits.append(row)
        print(row, flush=True)
        if not row["candidate_checker"][0] or base_calls != trial_calls:
            break
    required = audits[:10]
    safe = len(required) == 10 and all(
        row["base_checker"][0]
        and row["candidate_checker"][0]
        and row["base_exact_calls"] == row["candidate_exact_calls"]
        for row in required
    )
    timing = paired(public) if safe else None
    result = {
        "experiment": "E1544 mixed512 lowrank residual-score top16",
        "submission_sha256": EXPECTED,
        "audits": audits,
        "parent_timing": timing,
        "decision": "PROMOTION_CANDIDATE" if timing and timing["paired_saving_median_ms"] >= 0.1 and timing["wins"] >= 28 else "NO_GO",
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
