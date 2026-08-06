"""E1693: consolidate the analytic n352 complement Gram into one product.

For B=L_tail^T, G=L^T L and C=(2I-G)B, the twice-projected coordinate
complement is H=E-LC and

    H^T H = I + C^T(GC-B) - B^T C
            = I + [C; B]^T [GC-B; -C].

The last form replaces E1679's three final small GEMMs with one 176x352x176
GEMM.  This is still a framework prototype; it tests whether the algebraic
fusion is close enough to justify a custom persistent implementation.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1679_n352_analytic_high_cqr import inverse_transpose
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3038f555e1a1dadd3de30b842d93af3f47249cb66e3183c5ec0519f3b08534b3"
OUTPUT = ROOT / "results/e1693_n352_consolidated_analytic_cqr.json"
ORIGINAL = sub._e202_n352_low_only_split
ROTATIONS = (17, 5907, 99173, 20260703)


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate(data, lanczos_stats):
    batch, n, _ = data.shape
    rank = n // 2
    center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    _, lower_bound, upper_bound = lanczos_stats
    radius = torch.maximum(
        (lower_bound - center).abs(), (upper_bound - center).abs()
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
    gram = low.mT @ low
    b = low[:, rank:, :].mT
    c = torch.baddbmm(b, gram, b, beta=2.0, alpha=-1.0)
    d = torch.baddbmm(-b, gram, c, beta=1.0, alpha=1.0)
    left = torch.cat((c, b), dim=1)
    right = torch.cat((d, -c), dim=1)
    high_gram = left.mT @ right
    high_gram.diagonal(dim1=-2, dim2=-1).add_(1.0)
    high_lower = torch.empty_like(high_gram)
    sub._e202_n352_potrf176_kernel().launch(
        (batch, 1, 1),
        (640, 1, 1),
        (high_gram, high_lower, batch, 1.0e-6),
        shared_mem=(176 * 176 + 1) * 4,
    )
    inverse_t = inverse_transpose(high_lower)
    weighted = c @ inverse_t
    high = -(low @ weighted)
    high[:, rank:, :].add_(inverse_t)

    torch.set_float32_matmul_precision("high")
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    torch.set_float32_matmul_precision(previous)
    children = torch.cat(
        (transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0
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
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data, pairs=32):
    parent(data, False)
    parent(data, True)
    torch.cuda.synchronize()
    production, trial, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            label = "candidate" if enabled else "production"
            local[label] = elapsed(lambda enabled=enabled: parent(data, enabled))
            (trial if enabled else production).append(local[label])
        savings.append(local["production"] - local["candidate"])
    return {
        "production_median_ms": statistics.median(production),
        "candidate_median_ms": statistics.median(trial),
        "paired_saving_median_ms": statistics.median(savings),
        "candidate_faster_pairs": sum(value > 0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    data = generate_input(40, 352, 1, benchmark_input_seed(123456), "dense")
    production = parent(data, False)
    trial = parent(data, True)
    torch.cuda.synchronize()
    initial = {
        "production_checker": list(check_implementation(data, production)),
        "candidate_checker": list(check_implementation(data, trial)),
        "vectors_max_abs": float((production[0] - trial[0]).abs().amax()),
        "values_max_abs": float((production[1] - trial[1]).abs().amax()),
    }
    timing = paired(data) if initial["candidate_checker"][0] else None
    rotations = []
    if timing is not None and timing["paired_saving_median_ms"] >= 0.02:
        for rotation in ROTATIONS:
            declared = _combine(123456, rotation)
            rotated = generate_input(
                40, 352, 1, benchmark_input_seed(declared), "dense"
            )
            rotations.append({
                "rotation": rotation,
                "checker": list(check_implementation(rotated, parent(rotated, True))),
            })
    result = {
        "experiment": "E1693 n352 consolidated analytic CQR",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "initial": initial,
        "parent_ab": timing,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if timing is not None
            and timing["paired_saving_median_ms"] >= 0.02
            and len(rotations) == len(ROTATIONS)
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
