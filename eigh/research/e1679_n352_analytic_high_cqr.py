"""E1679: analytic high-space CQR across the projection/CQR boundary.

For H = E - L C, form H.T@H from the small matrices G=L.T@L and
B=E.T@L, factor it, then construct H R^-1 without materializing H before its
Gram.  This preserves the existing two-projection algebra C=(2I-G)B while
replacing several 352x176x176 products and a full-height TRSM with small
176-cubed work plus one final large product.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import functools
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "48ef40fc41ee5eb8101c4b693cc079a0bb7bb7e6770a0a0295e1145aedfa6198"
OUTPUT = ROOT / "results/e1679_n352_analytic_high_cqr.json"
ORIGINAL = sub._e202_n352_low_only_split
ROTATIONS = (17, 5907, 99173, 20260703)
INVERSE_NAME = "e1679_inverse_lt176_implicit_identity"
SMALL_PRECISION = "highest"
FINAL_PRECISION = "highest"


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@functools.cache
def inverse_kernel():
    source = sub._N176_CHOLESKYQR_SOURCE.replace(
        "right_trsm176_block16_rows32", INVERSE_NAME, 1
    )
    old = '''        const int row = row_base + local_row;
        rhs[index] = row < rows
            ? source[(long long)row * N + column] : 0.0f;'''
    new = '''        const int row = row_base + local_row;
        rhs[index] = row < rows && row == column ? 1.0f : 0.0f;'''
    if source.count(old) != 1:
        raise RuntimeError("E1679 inverse identity anchor changed")
    source = source.replace(old, new, 1)
    return sub.CUDAKernel(sub._fast_nvrtc_compile(source, INVERSE_NAME), INVERSE_NAME)


@torch.no_grad()
def inverse_transpose(lower):
    output = torch.empty_like(lower)
    inverse_kernel().launch(
        (lower.shape[0], 11, 1),
        (256, 1, 1),
        (lower, lower, output, lower.shape[0], 176),
        shared_mem=176 * 33 * 4,
    )
    return output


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
    torch.set_float32_matmul_precision(SMALL_PRECISION)
    gram = low.mT @ low
    tail_transpose = low[:, rank:, :].mT
    correction = torch.baddbmm(
        tail_transpose, gram, tail_transpose, beta=2.0, alpha=-1.0
    )
    mixed = tail_transpose.mT @ correction
    gram_correction = gram @ correction
    high_gram = correction.mT @ gram_correction
    high_gram = high_gram - mixed - mixed.mT
    high_gram.diagonal(dim1=-2, dim2=-1).add_(1.0)
    high_lower = torch.empty_like(high_gram)
    sub._e202_n352_potrf176_kernel().launch(
        (batch, 1, 1),
        (640, 1, 1),
        (high_gram, high_lower, batch, 1.0e-6),
        shared_mem=(176 * 176 + 1) * 4,
    )
    inverse_t = inverse_transpose(high_lower)
    weighted = correction @ inverse_t
    torch.set_float32_matmul_precision(FINAL_PRECISION)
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
    samples = {"production": [], "candidate": []}
    savings = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            label = "candidate" if enabled else "production"
            local[label] = elapsed(lambda enabled=enabled: parent(data, enabled))
            samples[label].append(local[label])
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
    actual = generate_input(40, 352, 1, benchmark_input_seed(123456), "dense")
    production = parent(actual, False)
    trial = parent(actual, True)
    torch.cuda.synchronize()
    initial = {
        "production_checker": list(check_implementation(actual, production)),
        "candidate_checker": list(check_implementation(actual, trial)),
        "finite": bool(torch.isfinite(trial[0]).all() and torch.isfinite(trial[1]).all()),
        "vectors_max_abs": float((production[0] - trial[0]).abs().amax()),
        "values_max_abs": float((production[1] - trial[1]).abs().amax()),
    }
    timing = paired(actual) if initial["candidate_checker"][0] else None
    rotations = []
    if timing is not None and timing["paired_saving_median_ms"] >= 0.04:
        for rotation in ROTATIONS:
            declared = _combine(123456, rotation)
            data = generate_input(
                40, 352, 1, benchmark_input_seed(declared), "dense"
            )
            rotations.append({
                "rotation": rotation,
                "checker": list(check_implementation(data, parent(data, True))),
            })
    result = {
        "experiment": "E1679 n352 analytic high CQR",
        "submission_sha256": digest(),
        "default_queue_only": True,
        "initial": initial,
        "parent_ab": timing,
        "rotations": rotations,
        "decision": (
            "CONTINUE"
            if timing is not None
            and timing["paired_saving_median_ms"] >= 0.04
            and all(row["checker"][0] for row in rotations)
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
