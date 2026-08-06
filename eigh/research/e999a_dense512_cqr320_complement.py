"""E999a: lower-work top CQR320 plus owned-CQR192 complement screen.

The prototype never calls a generic rank-320 triangular solve.  CQR320 is
formed from two owned n160 POTRF/TRSM blocks; the 192-column tail starts from
the trailing coordinate frame and uses the existing owned rank192 CQR.
Timing uses synchronized wall clock on the default queue, with no queue or
timing-event API.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_SHA = "e33fa8517eeb50659ec8d0c930d4aeb15f3d4a5a0a49a49b598dd2c40a8ebb59"
OUTPUT = ROOT / "results/e999a_dense512_cqr320_complement_e33fa851.json"
ORIGINAL_QR = sub.mixed_qr_active


def digest() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def matrix_for(global_seed=None):
    declared = 1029 if global_seed is None else _combine(1029, global_seed)
    return generate_input(
        640, 512, 2, benchmark_input_seed(declared), "dense"
    )


def synchronized_elapsed(function):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter()
    output = function()
    torch.cuda.synchronize()
    return (time.perf_counter() - begin) * 1e3, output


def measure(function, repeats=12):
    for _ in range(3):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        elapsed, output = synchronized_elapsed(function)
        samples.append(elapsed)
        del output
    return {
        "median_ms": statistics.median(samples),
        "best_ms": min(samples),
        "samples_ms": samples,
    }


def paired_measure(baseline, candidate, pairs=24):
    baseline(); candidate(); candidate(); baseline(); torch.cuda.synchronize()
    old, new = [], []
    for index in range(pairs):
        calls = ((baseline, old), (candidate, new))
        if index & 1:
            calls = tuple(reversed(calls))
        for function, samples in calls:
            elapsed, output = synchronized_elapsed(function)
            samples.append(elapsed)
            del output
    savings = [a - b for a, b in zip(old, new)]
    return {
        "baseline_median_ms": statistics.median(old),
        "candidate_median_ms": statistics.median(new),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "pairs": pairs,
        "baseline_samples_ms": old,
        "candidate_samples_ms": new,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def capture_basis(data):
    captured = []

    def wrapper(matrix, *, complete, module=None):
        if tuple(matrix.shape[1:]) == (512, 320) and complete and module is None:
            captured.append(matrix.clone())
        return ORIGINAL_QR(matrix, complete=complete, module=module)

    sub.mixed_qr_active = wrapper
    try:
        output = sub.custom_kernel(data)
        del output
        torch.cuda.synchronize()
    finally:
        sub.mixed_qr_active = ORIGINAL_QR
    if len(captured) != 1:
        raise RuntimeError(f"expected one active320 basis, got {len(captured)}")
    return captured[0]


@torch.no_grad()
def block_cqr320(matrix, *, ridge=1.0e-6, gram_precision="highest"):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(gram_precision)
    gram = matrix.mT @ matrix
    g00 = gram[:, :160, :160].contiguous()
    g10 = gram[:, 160:, :160].contiguous()
    g11 = gram[:, 160:, 160:].contiguous()
    l00 = sub._e083_potrf160(g00, ridge)
    l10 = sub._e083_trsm160(g10, l00)
    schur = torch.baddbmm(g11, l10, l10.mT, beta=1.0, alpha=-1.0)
    l11 = sub._e083_potrf160(schur.contiguous(), ridge)
    q0 = sub._e083_trsm160(matrix[:, :, :160].contiguous(), l00)
    rhs1 = torch.baddbmm(
        matrix[:, :, 160:].contiguous(),
        q0,
        l10.mT,
        beta=1.0,
        alpha=-1.0,
    )
    q1 = sub._e083_trsm160(rhs1.contiguous(), l11)
    result = torch.cat((q0, q1), dim=2)
    torch.set_float32_matmul_precision(previous)
    return result


@torch.no_grad()
def newton(top, *, precision="highest"):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(precision)
    gram = top.mT @ top
    top = torch.baddbmm(top, top, gram, beta=1.5, alpha=-0.5)
    torch.set_float32_matmul_precision(previous)
    return top


@torch.no_grad()
def coordinate_tail(top, *, projections=1, cqr_passes=1):
    batch, n, rank = top.shape
    if (n, rank) != (512, 320):
        raise ValueError(top.shape)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    tail = torch.eye(n, device=top.device, dtype=top.dtype)[:, rank:]
    tail = tail.expand(batch, -1, -1).clone()
    # Q.T E_tail is exactly Q_bottom.T; avoid the first extra projection GEMM.
    tail = tail - top @ top[:, rank:, :].mT
    for _ in range(1, projections):
        tail = torch.baddbmm(
            tail, top, top.mT @ tail, beta=1.0, alpha=-1.0
        )
    for _ in range(cqr_passes):
        tail = sub._rankdef_cqr192(
            tail, ridge=1.0e-7, gram_precision="highest"
        )
    torch.set_float32_matmul_precision(previous)
    return tail


@torch.no_grad()
def candidate_complete(
    basis,
    *,
    top_kind="cqr1",
    tail_projections=1,
    tail_cqr_passes=1,
):
    if top_kind == "cqr1":
        top = block_cqr320(basis)
    elif top_kind == "cqr1_newton":
        top = newton(block_cqr320(basis))
    elif top_kind == "cqr2":
        top = block_cqr320(block_cqr320(basis))
    elif top_kind == "householder":
        top = ORIGINAL_QR(basis, complete=False, module=None)
    else:
        raise ValueError(top_kind)
    tail = coordinate_tail(
        top, projections=tail_projections, cqr_passes=tail_cqr_passes
    )
    return torch.cat((top, tail), dim=2)


def factor_metrics(basis, complete, reference_top):
    top = complete[:, :, :320]
    tail = complete[:, :, 320:]
    top_gram = top.mT @ top
    tail_gram = tail.mT @ tail
    cross = top.mT @ tail
    top_identity = torch.eye(320, device=basis.device)
    tail_identity = torch.eye(192, device=basis.device)
    overlap = reference_top.mT @ top
    singular = torch.linalg.svdvals(overlap[:32])
    return {
        "finite": bool(torch.isfinite(complete).all().item()),
        "top_orth_l1_max": float(
            (top_gram - top_identity).abs().sum(dim=1).amax().item()
        ),
        "tail_orth_l1_max": float(
            (tail_gram - tail_identity).abs().sum(dim=1).amax().item()
        ),
        "cross_l1_max": float(cross.abs().sum(dim=1).amax().item()),
        "sample32_subspace_min_singular": float(singular.amin().item()),
    }


@contextlib.contextmanager
def patched_variant(config):
    calls = {"count": 0}

    def wrapper(matrix, *, complete, module=None):
        if tuple(matrix.shape[1:]) == (512, 320) and complete and module is None:
            calls["count"] += 1
            return candidate_complete(matrix, **config)
        return ORIGINAL_QR(matrix, complete=complete, module=module)

    sub.mixed_qr_active = wrapper
    try:
        yield calls
    finally:
        sub.mixed_qr_active = ORIGINAL_QR


@torch.no_grad()
def candidate_parent(data, config):
    with patched_variant(config) as calls:
        output = sub.custom_kernel(data)
    if calls["count"] != 1:
        raise RuntimeError(f"unexpected active320 coverage: {calls}")
    return output


@torch.no_grad()
def main():
    if digest() != EXPECTED_SHA:
        raise RuntimeError(f"source drift: {digest()}")
    data = matrix_for()
    basis = capture_basis(data)
    reference = ORIGINAL_QR(basis, complete=True, module=None)
    reference_top = reference[:, :, :320]

    # Condition screen on 64 real bases.  The original basis has normalized
    # columns but is not yet an orthonormal frame.
    sample_gram = basis[:64].mT @ basis[:64]
    sample_eigenvalues = torch.linalg.eigvalsh(sample_gram)
    condition = {
        "sample_batch": 64,
        "lambda_min": float(sample_eigenvalues.amin().item()),
        "lambda_max": float(sample_eigenvalues.amax().item()),
        "condition_max": float(
            (sample_eigenvalues[:, -1] / sample_eigenvalues[:, 0].clamp_min(1e-30))
            .amax()
            .item()
        ),
    }

    baseline_stage = measure(
        lambda: ORIGINAL_QR(basis, complete=True, module=None), 16
    )
    configs = {
        "cqr1_p1_c1": {
            "top_kind": "cqr1",
            "tail_projections": 1,
            "tail_cqr_passes": 1,
        },
        "cqr1_p2_c1": {
            "top_kind": "cqr1",
            "tail_projections": 2,
            "tail_cqr_passes": 1,
        },
        "cqr1_newton_p1_c1": {
            "top_kind": "cqr1_newton",
            "tail_projections": 1,
            "tail_cqr_passes": 1,
        },
        "cqr2_p1_c1": {
            "top_kind": "cqr2",
            "tail_projections": 1,
            "tail_cqr_passes": 1,
        },
        "householder_p1_c1": {
            "top_kind": "householder",
            "tail_projections": 1,
            "tail_cqr_passes": 1,
        },
    }
    variants = {}
    for name, config in configs.items():
        output = candidate_complete(basis, **config)
        variants[name] = {
            "metrics": factor_metrics(basis, output, reference_top),
            "stage": measure(
                lambda config=config: candidate_complete(basis, **config), 12
            ),
        }
        print(name, variants[name], flush=True)
        del output

    eligible = [
        name
        for name, row in variants.items()
        if row["metrics"]["finite"]
        and row["metrics"]["top_orth_l1_max"] < 1.0e-2
        and row["metrics"]["tail_orth_l1_max"] < 1.0e-2
        and row["metrics"]["cross_l1_max"] < 1.0e-2
        and baseline_stage["median_ms"] - row["stage"]["median_ms"] >= 0.5
    ]

    selected = None
    actual_checker = None
    parent = None
    rotations = []
    if eligible:
        selected = min(
            eligible, key=lambda name: variants[name]["stage"]["median_ms"]
        )
        config = configs[selected]
        output = candidate_parent(data, config)
        actual_checker = list(check_implementation(data, output))
        del output
        if actual_checker[0]:
            parent = paired_measure(
                lambda: sub.custom_kernel(data),
                lambda: candidate_parent(data, config),
                pairs=24,
            )
        if (
            parent is not None
            and parent["paired_saving_median_ms"] >= 0.5
            and parent["wins"] >= 16
        ):
            for seed in (17, 5907):
                local = matrix_for(seed)
                output = candidate_parent(local, config)
                checker = list(check_implementation(local, output))
                rotations.append({"global_seed": seed, "checker": checker})
                del local, output

    decision = (
        "GO"
        if selected is not None
        and actual_checker is not None
        and actual_checker[0]
        and parent is not None
        and parent["paired_saving_median_ms"] >= 0.5
        and parent["wins"] >= 16
        and len(rotations) == 2
        and all(row["checker"][0] for row in rotations)
        else "NO_GO"
    )
    result = {
        "experiment": "E999a dense512 CQR320 + coordinate CQR192 complement",
        "submission_sha256": EXPECTED_SHA,
        "source_unchanged": digest() == EXPECTED_SHA,
        "captured_shape": list(basis.shape),
        "condition": condition,
        "baseline_stage": baseline_stage,
        "variants": variants,
        "eligible": eligible,
        "selected": selected,
        "actual_checker": actual_checker,
        "parent24": parent,
        "rotations": rotations,
        "decision": decision,
        "submission_modified": False,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
