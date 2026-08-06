"""E1655: reassociate n352's mandatory second high-space projection.

Production forms ``H0 = E - L B`` and then ``H = H0 - L(L.T H0)``.
The candidate preserves that projection algebraically as
``H = E - L ((2 I - L.T L) B)``.  This replaces three 352x176x176 products
with two such products and one 176-cubed product.  Research only.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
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


EXPECTED = "0879d70e3666d6d049a484917af2da9d456d9ec0d3f2be7b7ea3a2e9f69c5726"
OUTPUT = ROOT / "results/e1655_n352_high_projection_reassociation.json"
ORIGINAL = sub._e202_n352_low_only_split
ROTATIONS = (17, 5907, 99173, 20260703)


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data, lanczos_stats):
    batch, n, _ = data.shape
    rank = n // 2
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    _, lower, upper = lanczos_stats
    radius = torch.maximum(
        (lower - center).abs(), (upper - center).abs()
    ).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric_half(data, center, radius)
    sign = sub._e202_n352_symmetric_sign(sign, 7)
    low_projector = sub._e483_half_sign_projector(sign)
    operator = sub._e202_n352_symmetric_square(low_projector)
    operator = sub._e202_n352_symmetric_square(operator)
    low = operator[:, :, :rank].contiguous()
    low = sub._e202_n352_cqr176(low)
    low = operator @ low
    low = sub._e202_n352_cqr176(low)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    tail = low[:, rank:, :].mT
    gram = low.mT @ low
    correction = torch.baddbmm(tail, gram, tail, beta=2.0, alpha=-1.0)
    high = torch.baddbmm(
        eye[:, :, rank:], low, correction, beta=1.0, alpha=-1.0
    )
    torch.set_float32_matmul_precision("high")
    high = sub._e202_n352_cqr176(high)
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    torch.set_float32_matmul_precision(previous)
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]),
        dim=0,
    ).contiguous()
    return basis, children


@contextmanager
def patched(enabled):
    sub._e202_n352_low_only_split = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e202_n352_low_only_split = ORIGINAL


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(data, pairs):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            label = "candidate" if enabled else "production"
            value = elapsed(lambda value=enabled: parent(data, value))
            samples[label].append(value)
            local[label] = value
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "pairs": pairs,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    actual = generate_input(
        40, 352, 1, benchmark_input_seed(123456), "dense"
    )
    production = parent(actual, False)
    trial = parent(actual, True)
    initial = {
        "production_checker": list(check_implementation(actual, production)),
        "candidate_checker": list(check_implementation(actual, trial)),
        "vectors_max_abs": float((production[0] - trial[0]).abs().amax()),
        "values_max_abs": float((production[1] - trial[1]).abs().amax()),
    }
    timing = paired(actual, 32) if initial["candidate_checker"][0] else None
    rotation_rows = []
    if timing is not None and timing["paired_saving_median_ms"] >= 0.04:
        for rotation in ROTATIONS:
            declared = _combine(123456, rotation)
            data = generate_input(
                40, 352, 1, benchmark_input_seed(declared), "dense"
            )
            output = parent(data, True)
            rotation_rows.append(
                {
                    "rotation": rotation,
                    "checker": list(check_implementation(data, output)),
                }
            )
    result = {
        "experiment": "E1655 n352 high projection reassociation",
        "submission_sha256": digest(),
        "identity": "H=E-LB-L(L.T(E-LB))=E-L((2I-L.TL)B)",
        "default_queue_only": True,
        "initial": initial,
        "parent_ab": timing,
        "rotations": rotation_rows,
        "decision": (
            "CONTINUE"
            if timing is not None
            and timing["paired_saving_median_ms"] >= 0.04
            and all(row["checker"][0] for row in rotation_rows)
            else "NO_GO"
        ),
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
