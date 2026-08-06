"""E1193: route-local compact active256 QR for mixed512 spectrum matrices."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1057_b32_publish_barrier import paired


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "6b1dc406e57b992e91a0be21b9e4853679c10db278c0c274154ca2fd714d0b8d"
OUTPUT = ROOT / "results/e1193_mixed512_spectrum_compact_active256.json"
ORIGINAL_PRE = sub._e484_mixed_spectrum_pre
ORIGINAL_QR = sub.mixed_qr_active


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


@torch.no_grad()
def candidate_pre(data: torch.Tensor):
    batch, n, _ = data.shape
    rank = n // 2
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        ratio = 10.0 ** (2.0 / 511.0)
        energy = 0.01 * 0.01 * (ratio**512 - 1.0) / (ratio - 1.0)
        scale = data.square().sum(dim=(-2, -1)).sqrt() / (energy**0.5)
        sign = sub._scale_matrix_half(data, scale, coefficient=1.2)
        for _ in range(19):
            square = sign @ sign
            sign = torch.baddbmm(sign, sign, square, beta=1.5, alpha=-0.5)
        projector = sub._e483_half_sign_projector(sign)
        operator = projector @ projector
        operator = operator @ operator
        low_indices = (
            operator.diagonal(dim1=-2, dim2=-1).topk(rank, dim=-1).indices
        )
        low = operator.gather(
            2, low_indices[:, None, :].expand(-1, n, -1)
        ).contiguous()
        low = sub._e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1.0e-6
        )
        low = operator @ low
        low = sub._e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1.0e-6
        )
        low = operator @ low
        low = sub._e084_cholesky_orthonormalize256(
            low, passes=1, ridge=1.0e-6
        )
        basis = sub._lapack_active256_complete(low.contiguous())
        low = basis[:, :, :rank]
        high = basis[:, :, rank:]
        transformed = basis.mT @ data @ basis
        leaves = torch.cat(
            (
                transformed[:, :rank, :rank],
                transformed[:, rank:, rank:],
            ),
            dim=0,
        ).contiguous()
        return leaves, (data, low, high)
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(value):
    sub._e484_mixed_spectrum_pre = candidate_pre if value else ORIGINAL_PRE
    try:
        yield
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE


@torch.no_grad()
def parent(data, value):
    with patched(value):
        return sub.custom_kernel(data)


@torch.no_grad()
def capture_spectrum(data):
    captured = []

    def capture(value):
        captured.append(value.detach().clone())
        return ORIGINAL_PRE(value)

    sub._e484_mixed_spectrum_pre = capture
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub._e484_mixed_spectrum_pre = ORIGINAL_PRE
    if len(captured) != 1:
        raise RuntimeError(f"expected one spectrum subgroup, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def capture_low(data):
    captured = []

    def capture(matrix, *, complete, module=None):
        captured.append(matrix.detach().clone())
        return ORIGINAL_QR(matrix, complete=complete, module=module)

    sub.mixed_qr_active = capture
    try:
        output = ORIGINAL_PRE(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub.mixed_qr_active = ORIGINAL_QR
    if len(captured) != 1:
        raise RuntimeError(f"expected one QR seed, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(
        640, 512, 2, benchmark_input_seed(770001), "mixed"
    )
    spectrum = capture_spectrum(data)
    low = capture_low(spectrum)
    baseline = ORIGINAL_QR(low, complete=True, module=None)
    trial = sub._lapack_active256_complete(low)
    equality = {
        "spectrum_shape": list(spectrum.shape),
        "low_shape": list(low.shape),
        "basis": bool(torch.equal(baseline, trial)),
        "max_abs": float((baseline - trial).abs().amax()),
    }
    checker = list(check_implementation(data, parent(data, True)))
    stage = paired(
        lambda: ORIGINAL_QR(low, complete=True, module=None),
        lambda: sub._lapack_active256_complete(low),
        24,
    )
    parent_timing = None
    if checker[0] and stage["paired_saving_median_ms"] >= 0.02:
        parent_timing = paired(
            lambda: parent(data, False), lambda: parent(data, True), 48
        )
    result = {
        "experiment": "E1193 mixed512 spectrum compact active256 QR",
        "submission_sha256": EXPECTED,
        "equality": equality,
        "checker": checker,
        "stage_timing": stage,
        "parent_timing": parent_timing,
        "submission_sha256_at_finish": digest(),
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
