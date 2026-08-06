"""E611: replace dense512's full Newton with a second top320 Newton."""

from __future__ import annotations

import contextlib
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from utils import clear_l2_cache


ORIGINAL = sub._e083_dense512


@torch.no_grad()
def candidate(data: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        basis = data @ data[:, :, :320]
        basis = sub.normalize_columns_(basis)
        complete = sub.mixed_qr_active(
            basis.contiguous(), complete=True, module=None
        )
        top = complete[:, :, :320]
        tail = complete[:, :, 320:]
        projected = top.mT @ data @ top
        rotation, top_values = sub._e083_split320(projected)

        top = top @ rotation
        top_gram = top.mT @ top
        top_gram.mul_(-0.5)
        top_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        top = top @ top_gram
        cross = top.mT @ tail
        tail = torch.baddbmm(tail, top, cross, beta=1.0, alpha=-1.0)
        tail_gram = tail.mT @ tail
        tail_gram.mul_(-0.5)
        tail_gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        tail = tail @ tail_gram
        return sub._e159_dense512_merge(top, tail, top_values)
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(enabled: bool):
    sub._e083_dense512 = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._e083_dense512 = ORIGINAL


@torch.no_grad()
def parent(data: torch.Tensor, enabled: bool):
    with patched(enabled):
        return sub.custom_kernel(data)


def timed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    elapsed = float(begin.elapsed_time(end))
    del output
    return elapsed


@torch.no_grad()
def main() -> None:
    data = generate_input(640, 512, 2, 1071, "dense")
    production = parent(data, False)
    output = parent(data, True)
    checks = {
        "production": check_implementation(data, production),
        "candidate": check_implementation(data, output),
    }
    print("checks", checks, flush=True)
    if not checks["candidate"][0]:
        raise SystemExit("candidate failed actual")
    for enabled in (False, True, True, False):
        parent(data, enabled)
    samples = {False: [], True: []}
    savings = []
    for index in range(32):
        order = (False, True) if index % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = timed(lambda enabled=enabled: parent(data, enabled))
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    print(
        "timing",
        {"production_median_ms": statistics.median(samples[False]),
         "candidate_median_ms": statistics.median(samples[True]),
         "paired_saving_median_ms": statistics.median(savings),
         "candidate_faster": sum(value > 0.0 for value in savings),
         "production_samples_ms": samples[False],
         "candidate_samples_ms": samples[True],
         "paired_savings_ms": savings},
        flush=True,
    )


if __name__ == "__main__":
    main()
