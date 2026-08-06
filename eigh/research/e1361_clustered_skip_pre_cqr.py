"""E1361: retest preliminary CQR170 deletion after active-QR/Newton upgrades."""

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
OUTPUT = ROOT / "results/e1361_clustered_skip_pre_cqr.json"
ORIGINAL = sub._clustered512_eigh_qr
ROTATIONS = (3, 17, 42, 123, 1729, 5907, 99173, 271828, 314159, 8675309, 20260703)


@torch.no_grad()
def candidate(data, *, fast_active=False):
    previous = torch.get_float32_matmul_precision()
    batch, n, _ = data.shape
    rank = 170
    torch.set_float32_matmul_precision("highest")
    low = sub.clustered_low_projector_512(data, rank=rank)
    low = torch.baddbmm(low, data, low, beta=0.5, alpha=-0.5)
    if fast_active:
        torch.set_float32_matmul_precision("high")
    vectors = sub._clustered_qr_active176(sub.clustered_pack_qr_seed176(low))
    if fast_active:
        gram = vectors.mT @ vectors
        gram.mul_(-0.5)
        gram.diagonal(dim1=-2, dim2=-1).add_(1.5)
        vectors = vectors @ gram
        torch.set_float32_matmul_precision("highest")
    values = torch.cat(
        (
            -torch.ones((batch, rank), device=data.device),
            torch.ones((batch, n - rank), device=data.device),
        ),
        dim=1,
    )
    if fast_active:
        indices = sub._clustered_guard8(data, vectors, values)
    else:
        boundary_vectors = vectors[:, :, 169:171]
        residual = data @ boundary_vectors - boundary_vectors * values[:, None, 169:171]
        sampled_scale = data[:, ::32, :].abs().sum(dim=2).amax(dim=1).clamp_min(1.0e-30)
        threshold = 0.975 * 200.0 * float(n) * torch.finfo(torch.float32).eps
        scores = residual.abs().sum(dim=1).amax(dim=1) / sampled_scale
        risk = (~torch.isfinite(scores)) | (scores > threshold)
        indices = torch.nonzero(risk, as_tuple=False).flatten()
    candidate.last_fallback_rows = 0 if indices is None else int(indices.numel())
    if indices is not None and indices.numel():
        exact_values, exact_vectors = torch.linalg.eigh(data.index_select(0, indices).contiguous())
        vectors = vectors.clone()
        values = values.clone()
        vectors[indices] = exact_vectors
        values[indices] = exact_values
    torch.set_float32_matmul_precision(previous)
    return vectors, values


candidate.last_fallback_rows = -1


@contextlib.contextmanager
def patched(enabled):
    sub._clustered512_eigh_qr = candidate if enabled else ORIGINAL
    try:
        yield
    finally:
        sub._clustered512_eigh_qr = ORIGINAL


def matrix(rotation=None):
    declared = 770004 if rotation is None else _combine(770004, rotation)
    return generate_input(640, 512, 0, benchmark_input_seed(declared), "clustered")


@torch.no_grad()
def call(data, enabled):
    with patched(enabled):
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
    samples = {False: [], True: []}
    savings = []
    for pair in range(pairs):
        order = (False, True) if pair % 2 == 0 else (True, False)
        row = {}
        for enabled in order:
            row[enabled] = event_ms(lambda enabled=enabled: call(data, enabled))
            samples[enabled].append(row[enabled])
        savings.append(row[False] - row[True])
    return {
        "production_median_ms": statistics.median(samples[False]),
        "candidate_median_ms": statistics.median(samples[True]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "production_ms": samples[False],
        "candidate_ms": samples[True],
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
        row = {"rotation": rotation, "checker": check, "fallback_rows": candidate.last_fallback_rows}
        checks.append(row)
        print(row, flush=True)
        if not check[0] or row["fallback_rows"]:
            break
    timing = paired(matrix(), 32) if len(checks) == len(ROTATIONS) + 1 and all(row["checker"][0] and row["fallback_rows"] == 0 for row in checks) else None
    result = {
        "experiment": "E1361 clustered512 delete preliminary CQR170",
        "submission_sha256": digest,
        "checks": checks,
        "timing": timing,
        "decision": (
            "ADVANCE"
            if timing is not None
            and timing["paired_saving_median_ms"] >= 0.25
            and timing["wins"] >= 24
            else "NO_GO"
        ),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
