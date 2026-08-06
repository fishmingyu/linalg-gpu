"""E1357: test deleting the first of two low-space CQR176 checkpoints at n352."""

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
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED = "cb3df8cfff4b5ce65add5646cc8f5a4f421fe0dbdf3e0630574a9b2e09b17aff"
OUTPUT = ROOT / "results/e1357_n352_skip_first_cqr.json"
ORIGINAL = sub._e202_n352_low_only_split
ROTATIONS = (3, 17, 42, 123, 1729, 5907, 99173, 271828, 314159, 8675309, 20260703)


@torch.no_grad()
def candidate_split(data, lanczos_stats):
    batch, n, _ = data.shape
    rank = n // 2
    eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
    center = data.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    _, lower, upper = lanczos_stats
    radius = torch.maximum((lower - center).abs(), (upper - center).abs()).clamp_min(1.0e-20) * 1.2
    sign = sub._shift_scale_symmetric_half(data, center, radius)
    sign = sub._e202_n352_symmetric_sign(sign, 7)
    low_projector = sub._e483_half_sign_projector(sign)
    operator = sub._e202_n352_symmetric_square(low_projector)
    operator = sub._e202_n352_symmetric_square(operator)
    low = operator[:, :, :rank].contiguous()
    low = operator @ low
    low = sub._e202_n352_cqr176(low)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
    high = torch.baddbmm(high, low, low.mT @ high, beta=1.0, alpha=-1.0)
    torch.set_float32_matmul_precision("high")
    high = sub._e202_n352_cqr176(high)
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ data @ basis
    torch.set_float32_matmul_precision(previous)
    children = torch.cat((transformed[:, :rank, :rank], transformed[:, rank:, rank:]), dim=0).contiguous()
    return basis, children


@contextlib.contextmanager
def patched(candidate):
    sub._e202_n352_low_only_split = candidate_split if candidate else ORIGINAL
    try:
        yield
    finally:
        sub._e202_n352_low_only_split = ORIGINAL


def matrix(rotation=None):
    declared = 123456 if rotation is None else _combine(123456, rotation)
    return generate_input(40, 352, 1, benchmark_input_seed(declared), "dense")


@torch.no_grad()
def call(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def event_ms(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    milliseconds = float(begin.elapsed_time(end))
    del output
    return milliseconds


def paired(data, pairs):
    call(data, False)
    call(data, True)
    torch.cuda.synchronize()
    base, candidate, savings = [], [], []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        row = {}
        for selected in order:
            row[selected] = event_ms(lambda selected=selected: call(data, selected))
            (candidate if selected else base).append(row[selected])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(base),
        "candidate_median_ms": statistics.median(candidate),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_ms": base,
        "candidate_ms": candidate,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED:
        raise RuntimeError(f"source drift: {digest}")
    checks = []
    for rotation in (None, *ROTATIONS):
        data = matrix(rotation)
        output = call(data, True)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        checks.append({"rotation": rotation, "checker": check})
        print(rotation, check, flush=True)
        if not check[0]:
            break
    timing = paired(matrix(), 32) if all(row["checker"][0] for row in checks) else None
    result = {
        "experiment": "E1357 n352 skip first low-space CQR176",
        "submission_sha256": digest,
        "checks": checks,
        "timing": timing,
        "decision": (
            "ADVANCE"
            if timing is not None
            and timing["paired_saving_median_ms"] >= 0.12
            and timing["wins"] >= 24
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
