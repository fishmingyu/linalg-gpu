"""E610: obtain rankdef512 positive/null bases from one active-384 QR."""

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


ORIGINAL = sub._rankdef_eigh_512_guarded


@torch.no_grad()
def potrf192(matrix: torch.Tensor, ridge: float) -> torch.Tensor:
    output = torch.empty_like(matrix)
    sub._rankdef_potrf192_kernel().launch(
        (matrix.shape[0], 1, 1),
        (256, 1, 1),
        (matrix, output, matrix.shape[0], float(ridge)),
        shared_mem=(sub._RANKDEF_N192_TRI + 1) * 4,
    )
    return output


@torch.no_grad()
def cqr384(matrix: torch.Tensor, ridge: float) -> torch.Tensor:
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = matrix.mT @ matrix
    torch.set_float32_matmul_precision(previous)
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge * scale[:, None])
    l00 = potrf192(gram[:, :192, :192].contiguous(), ridge)
    l10 = sub._rankdef_right_solve192(
        gram[:, 192:, :192].contiguous(), l00
    )
    schur = torch.baddbmm(
        gram[:, 192:, 192:], l10, l10.mT, beta=1.0, alpha=-1.0
    )
    l11 = potrf192(schur.contiguous(), ridge)
    y0 = sub._rankdef_right_solve192(
        matrix[:, :, :192].contiguous(), l00
    )
    residual = torch.baddbmm(
        matrix[:, :, 192:], y0, l10.mT, beta=1.0, alpha=-1.0
    )
    y1 = sub._rankdef_right_solve192(residual.contiguous(), l11)
    return torch.cat((y0, y1), dim=-1)


@torch.no_grad()
def candidate(data: torch.Tensor):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        batch, n, _ = data.shape
        rank = 384
        positive = cqr384(data[:, :, :rank].contiguous(), 1.0e-6)
        # Filter only after the first factorization, avoiding the squared
        # condition number of a raw A^2 column sample.
        positive = cqr384((data @ positive).contiguous(), 1.0e-7)
        eye = torch.eye(n, device=data.device).expand(batch, -1, -1)
        null = eye[:, :, : n - rank] - (
            positive @ positive[:, : n - rank, :].mT
        )
        null = torch.baddbmm(
            null, positive, positive.mT @ null, beta=1.0, alpha=-1.0
        )
        null = sub._rankdef_cqr128(
            null, ridge=1.0e-7, gram_precision="high"
        )
        projected = positive.mT @ data @ positive
        rotation, positive_values = sub._rankdef_positive384_fast(projected)
        vectors = torch.cat((null, positive @ rotation), dim=-1)
        for _ in range(2):
            gram = vectors.mT @ vectors
            gram.mul_(-0.5)
            gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
            vectors = vectors @ gram
        values = torch.cat(
            (data.new_zeros((batch, n - rank)), positive_values), dim=1
        )
        return vectors, values
    finally:
        torch.set_float32_matmul_precision(previous)


@contextlib.contextmanager
def patched(enabled: bool):
    sub._rankdef_eigh_512_guarded = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._rankdef_eigh_512_guarded = ORIGINAL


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
    data = generate_input(640, 512, 0, 770045, "rankdef")
    production = parent(data, False)
    output = parent(data, True)
    print(
        "checks",
        {"production": check_implementation(data, production),
         "candidate": check_implementation(data, output)},
        flush=True,
    )
    if not check_implementation(data, output)[0]:
        raise SystemExit("candidate failed actual")
    for enabled in (False, True, True, False):
        parent(data, enabled)
    samples = {False: [], True: []}
    savings = []
    for index in range(24):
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
