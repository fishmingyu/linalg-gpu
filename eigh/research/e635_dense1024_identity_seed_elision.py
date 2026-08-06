"""E635: elide exact projector-times-coordinate-frame GEMMs.

For an asymmetric split the first range iteration starts from the leading
columns of the identity, so ``P @ I[:, :r]`` is exactly ``P[:, :, :r]``.
Likewise the first high-complement iteration from the trailing identity frame
is exactly ``(I-P)[:, :, r:]``.  This research-only patch preserves every
later range iteration, normalization, CQR checkpoint and parent correction.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
from pathlib import Path

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_HASH = "ee7e51edc22207fe761b40c005880862aff9ccf56d6da5ad6fd23a61530df0fe"
SPEC = (60, 1024, 2, 75342, "dense")
ROTATIONS = (1, 5907, 99173, 20260703)
ORIGINAL = sub._asymmetric_split_finish
ELIDE_LOW = True
ELIDE_HIGH = True


@torch.no_grad()
def candidate_finish(
    matrix: torch.Tensor,
    eye: torch.Tensor,
    low_projector: torch.Tensor,
    low: torch.Tensor,
    *,
    range_iterations: int,
    reorthogonalize_every: int,
    orthogonalize_fn,
    power_range_iteration: bool,
    high_iterations: int,
    direct_complement: bool,
    normalize_high: bool,
):
    # Leave unrelated power schedules untouched.  The production dense1024
    # root/child schedules both use the ordinary iteration below.
    if power_range_iteration or range_iterations < 1:
        return ORIGINAL(
            matrix,
            eye,
            low_projector,
            low,
            range_iterations=range_iterations,
            reorthogonalize_every=reorthogonalize_every,
            orthogonalize_fn=orthogonalize_fn,
            power_range_iteration=power_range_iteration,
            high_iterations=high_iterations,
            direct_complement=direct_complement,
            normalize_high=normalize_high,
        )

    # Iteration zero: P @ a leading coordinate frame is a column view.
    first_iteration = 0
    if ELIDE_LOW:
        low = low_projector[:, :, : low.shape[-1]].contiguous()
        if 1 % reorthogonalize_every == 0:
            low = orthogonalize_fn(
                low,
                passes=1,
                ridge=1.0e-6,
                final_ridge=1.0e-8,
                inverse_precision="highest",
            )
        else:
            sub.normalize_columns_(low)
        first_iteration = 1
    for iteration in range(first_iteration, range_iterations):
        low = low_projector @ low
        if (iteration + 1) % reorthogonalize_every == 0:
            low = orthogonalize_fn(
                low,
                passes=1,
                ridge=1.0e-6,
                final_ridge=1.0e-8,
                inverse_precision="highest",
            )
        else:
            sub.normalize_columns_(low)

    batch, n, rank = low.shape
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    if direct_complement:
        high = eye[:, :, rank:] - low @ low[:, rank:, :].mT
        high = torch.baddbmm(
            high,
            low,
            low.mT @ high,
            beta=1.0,
            alpha=-1.0,
        )
    else:
        high_projector = eye - low_projector
        if high_iterations and ELIDE_HIGH:
            # Iteration zero: (I-P) @ the trailing frame is its trailing view.
            high = high_projector[:, :, rank:].contiguous()
            if normalize_high:
                sub.normalize_columns_(high)
            torch.set_float32_matmul_precision(previous)
            for _ in range(1, high_iterations):
                high = high_projector @ high
                if normalize_high:
                    sub.normalize_columns_(high)
            torch.set_float32_matmul_precision("highest")
        elif high_iterations:
            high = eye[:, :, rank:].clone()
            torch.set_float32_matmul_precision(previous)
            for _ in range(high_iterations):
                high = high_projector @ high
                if normalize_high:
                    sub.normalize_columns_(high)
            torch.set_float32_matmul_precision("highest")
        else:
            high = eye[:, :, rank:].clone()
            torch.set_float32_matmul_precision(previous)
            torch.set_float32_matmul_precision("highest")
        high -= low @ (low.mT @ high)
    torch.set_float32_matmul_precision(previous)
    high = orthogonalize_fn(
        high,
        passes=1,
        ridge=1.0e-6,
        final_ridge=1.0e-8,
        inverse_precision="highest",
    )
    basis = torch.cat((low, high), dim=-1)
    transformed = basis.mT @ matrix @ basis
    children = torch.cat(
        (
            transformed[:, :rank, :rank],
            transformed[:, rank:, rank:],
        ),
        dim=0,
    ).contiguous()
    return basis, children


@contextlib.contextmanager
def patched(candidate: bool):
    if candidate:
        sub._asymmetric_split_finish = candidate_finish
    try:
        yield
    finally:
        sub._asymmetric_split_finish = ORIGINAL


def matrix_for(declared_seed: int = SPEC[3]):
    batch, n, cond, _, case = SPEC
    return generate_input(
        batch, n, cond, benchmark_input_seed(declared_seed), case
    )


@torch.no_grad()
def call(matrix: torch.Tensor, candidate: bool):
    with patched(candidate):
        return sub.custom_kernel(matrix)


@contextlib.contextmanager
def raw_certificate():
    original = sub._certify_eigh_output
    sub._certify_eigh_output = (
        lambda data, vectors, values, *args, **kwargs: (vectors, values)
    )
    try:
        yield
    finally:
        sub._certify_eigh_output = original


@torch.no_grad()
def raw_call(matrix: torch.Tensor, candidate: bool):
    with raw_certificate(), patched(candidate):
        return sub.custom_kernel(matrix)


@torch.no_grad()
def certificate_stats(matrix: torch.Tensor, output) -> dict:
    vectors, values = output
    n = matrix.shape[-1]
    chunks = []
    for numerator, denominator, left, right in (
        (1, 4, -16, 17),
        (1, 2, -16, 17),
        (3, 4, -16, 17),
    ):
        center = numerator * n // denominator
        chunks.append(
            torch.arange(center + left, center + right, device=matrix.device)
        )
    indices = torch.cat(chunks)
    selected = vectors.index_select(2, indices)
    selected_values = values.index_select(1, indices)
    residual = matrix @ selected - selected * selected_values[:, None, :]
    scale = matrix.abs().sum(dim=1).amax(dim=1).clamp_min(1.0e-30)
    eigen = residual.abs().sum(dim=1).amax(dim=1) / scale
    eye = torch.eye(selected.shape[-1], device=matrix.device)
    orth = (selected.mT @ selected - eye).abs().sum(dim=1).amax(dim=1)
    value_scale = values.abs().amax(dim=1).clamp_min(1.0)
    order = (values[:, :-1] - values[:, 1:]).amax(dim=1) / value_scale
    eps = torch.finfo(torch.float32).eps
    safe = (
        (eigen <= 0.975 * 200.0 * n * eps)
        & (orth <= 0.002)
        & (order <= 0.975 * 100.0 * n * eps)
        & torch.isfinite(eigen)
        & torch.isfinite(orth)
        & torch.isfinite(order)
    )
    return {
        "safe_count": int(safe.sum().item()),
        "batch": matrix.shape[0],
        "unsafe_indices": torch.nonzero(~safe).flatten().cpu().tolist(),
        "max_eigen_score": float(eigen.amax().item()),
        "max_orthogonality_score": float(orth.amax().item()),
        "max_ordering_score": float(order.amax().item()),
    }


def checked(matrix: torch.Tensor) -> dict:
    try:
        good, message = check_implementation(matrix, call(matrix, True))
        return {"passed": bool(good), "message": message, "error": None}
    except Exception as error:
        torch.cuda.synchronize()
        return {"passed": False, "message": "candidate raised", "error": repr(error)}


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(True)
    end = torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = begin.elapsed_time(end)
    del output
    return duration


def paired(baseline, candidate, pairs: int) -> dict:
    for function in (baseline, candidate, candidate, baseline):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    deltas = []
    for pair in range(pairs):
        order = (("production", baseline), ("candidate", candidate))
        if pair % 2:
            order = tuple(reversed(order))
        local = {}
        for name, function in order:
            sample = elapsed(function)
            samples[name].append(sample)
            local[name] = sample
        deltas.append(local["candidate"] - local["production"])
    production = statistics.median(samples["production"])
    candidate_time = statistics.median(samples["candidate"])
    return {
        "production_median_ms": production,
        "candidate_median_ms": candidate_time,
        "median_paired_delta_ms": statistics.median(deltas),
        "saving_ms": production - candidate_time,
        "speedup": production / candidate_time,
        "faster_pairs": sum(delta < 0 for delta in deltas),
        "pairs": pairs,
        "samples_ms": samples,
    }


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pairs", type=int, default=24)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results" / "e635_dense1024_identity_seed_elision.json",
    )
    args = parser.parse_args()
    digest = __import__("hashlib").sha256(
        (ROOT / "submission.py").read_bytes()
    ).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    current = int(torch.cuda.current_stream().cuda_stream)
    default = int(torch.cuda.default_stream().cuda_stream)
    if current != default:
        raise RuntimeError("E635 requires the default CUDA stream")
    matrix = matrix_for()
    correctness = checked(matrix)
    raw_production = raw_call(matrix, False)
    raw_candidate = raw_call(matrix, True)
    raw_screen = {
        "production_certificate": certificate_stats(matrix, raw_production),
        "candidate_certificate": certificate_stats(matrix, raw_candidate),
        "production_checker": check_implementation(matrix, raw_production),
        "candidate_checker": check_implementation(matrix, raw_candidate),
        "max_vector_difference": float(
            (raw_candidate[0] - raw_production[0]).abs().amax().item()
        ),
        "max_value_difference": float(
            (raw_candidate[1] - raw_production[1]).abs().amax().item()
        ),
    }
    timing = paired(
        lambda: call(matrix, False),
        lambda: call(matrix, True),
        args.pairs,
    )
    rotations = []
    if correctness["passed"] and timing["saving_ms"] >= 0.5:
        for global_seed in ROTATIONS:
            declared_seed = _combine(SPEC[3], global_seed)
            rotated = matrix_for(declared_seed)
            rotations.append(
                {
                    "global_seed": global_seed,
                    "declared_seed": declared_seed,
                    "actual_seed": benchmark_input_seed(declared_seed),
                    "checker": checked(rotated),
                }
            )
    promote = (
        correctness["passed"]
        and timing["saving_ms"] >= 0.5
        and len(rotations) == len(ROTATIONS)
        and all(row["checker"]["passed"] for row in rotations)
    )
    result = {
        "source_sha256": digest,
        "device": torch.cuda.get_device_name(),
        "stream": {"current": current, "default": default},
        "candidate": "identity_seed_elision_low_and_high",
        "correctness": correctness,
        "raw_screen": raw_screen,
        "timing": timing,
        "rotations": rotations,
        "decision": "PROMOTE_TO_PARENT32" if promote else "REJECT_OR_MORE_EVIDENCE",
        "submission_modified": False,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
