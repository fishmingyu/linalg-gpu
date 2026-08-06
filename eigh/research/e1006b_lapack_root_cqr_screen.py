"""E1006b screen replacements for LAPACK-even512's largest root CQR.

Only the first fast-root 640x512x256 CQR call is replaced.  RR96 repair and
the outer guarded fallback remain untouched.  Research-only, source locked,
default CUDA queue, no custom streams/events.
"""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f"
OUTPUT = ROOT / "results/e1006b_lapack_root_cqr_screen_5d7b5c06.json"
DECLARED = 780001
ROTATIONS = (271828, 17, 5907, 99173)
VARIANTS = (
    "identity",
    "normalize",
    "quintic10_high",
    "quintic12_high",
    "quintic14_high",
    "quintic16_high",
)
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_SAFE = sub._lapack_even_safe_solver


def digest():
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for(rotation=None):
    declared = DECLARED if rotation is None else _combine(DECLARED, rotation)
    return generate_input(
        640,
        512,
        0,
        benchmark_input_seed(declared),
        "lapack_dense_even_spectrum",
    )


def parse_variant(variant):
    prefix, precision = variant.rsplit("_", 1)
    return int(prefix.removeprefix("quintic")), precision


@torch.no_grad()
def invsqrt_cqr(value, variant, ridge):
    steps, precision = parse_variant(variant)
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = value.mT @ value
    scale = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1, keepdim=True)
    gram.diagonal(dim1=-2, dim2=-1).add_(ridge * scale)
    # Actual root lambda_max / mean(diag) stays below four.  Eight times the
    # mean is a conservative route-local upper scale without a host reduction.
    alpha = 8.0 * scale
    scaled = gram / alpha[:, :, None]
    identity = torch.eye(
        gram.shape[-1], device=value.device, dtype=value.dtype
    ).expand(value.shape[0], -1, -1)
    inverse_root = identity.clone()
    torch.set_float32_matmul_precision(precision)
    try:
        for _ in range(steps):
            error = identity - inverse_root @ (scaled @ inverse_root)
            factor = identity + 0.5 * error + 0.375 * (error @ error)
            inverse_root = inverse_root @ factor
            inverse_root = (inverse_root + inverse_root.mT) * 0.5
        inverse_root /= alpha.sqrt()[:, :, None]
        return value @ inverse_root
    finally:
        torch.set_float32_matmul_precision(previous)


@contextmanager
def patched(variant, audit=False):
    root_calls = 0
    fallback = {"calls": 0, "rows": 0}

    def cqr(value, **kwargs):
        nonlocal root_calls
        if value.shape[-2:] == (512, 256) and root_calls == 0:
            root_calls += 1
            if variant == "production":
                return ORIGINAL_CQR(value, **kwargs)
            if variant == "identity":
                return value
            if variant == "normalize":
                return sub.normalize_columns_(value)
            return invsqrt_cqr(
                value, variant, float(kwargs.get("ridge", 1.0e-5))
            )
        return ORIGINAL_CQR(value, **kwargs)

    def safe(value):
        fallback["calls"] += 1
        fallback["rows"] += int(value.shape[0])
        return ORIGINAL_SAFE(value)

    sub.cholesky_orthonormalize = cqr
    if audit:
        sub._lapack_even_safe_solver = safe
    try:
        yield fallback
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        sub._lapack_even_safe_solver = ORIGINAL_SAFE


@torch.no_grad()
def call(data, variant, audit=False):
    with patched(variant, audit) as fallback:
        output = sub.custom_kernel(data)
    return output, dict(fallback)


@torch.no_grad()
def capture_root(data):
    captured = None
    kwargs_out = None

    def cqr(value, **kwargs):
        nonlocal captured, kwargs_out
        if value.shape[-2:] == (512, 256) and captured is None:
            captured = value.detach().clone()
            kwargs_out = dict(kwargs)
        return ORIGINAL_CQR(value, **kwargs)

    sub.cholesky_orthonormalize = cqr
    try:
        output = sub.custom_kernel(data)
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
    if captured is None:
        raise RuntimeError("root CQR not captured")
    return output, captured, kwargs_out


def synchronized_ms(function):
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = function()
    torch.cuda.synchronize()
    value = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return value


def paired_parent(data, variant, pairs=24):
    for name in ("production", variant, variant, "production"):
        output, _ = call(data, name)
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "candidate": []}
    savings = []
    fallback_rows = []
    for pair in range(pairs):
        order = ("production", "candidate")
        if pair & 1:
            order = tuple(reversed(order))
        row = {}
        for label in order:
            name = "production" if label == "production" else variant
            clear_l2_cache()
            torch.cuda.synchronize()
            begin = time.perf_counter_ns()
            output, fallback = call(data, name, audit=True)
            torch.cuda.synchronize()
            row[label] = (time.perf_counter_ns() - begin) / 1.0e6
            samples[label].append(row[label])
            if label == "candidate":
                fallback_rows.append(fallback["rows"])
            del output
        savings.append(row["production"] - row["candidate"])
    return {
        "pairs": pairs,
        "production_median_ms": statistics.median(samples["production"]),
        "candidate_median_ms": statistics.median(samples["candidate"]),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0.0 for value in savings),
        "candidate_fallback_rows": fallback_rows,
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def stage_quality(value, output):
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    gram = output.mT @ output
    torch.set_float32_matmul_precision(previous)
    identity = torch.eye(256, device=value.device).expand(
        value.shape[0], -1, -1
    )
    error = gram - identity
    return {
        "finite": bool(torch.isfinite(output).all().item()),
        "orth_scaled_fro_max": float(
            (error.norm(dim=(-2, -1)) / 256**0.5).max()
        ),
        "orth_max_abs": float(error.abs().max()),
    }


@torch.no_grad()
def main():
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"source drift: {observed}")
    actual = matrix_for()
    baseline, root, root_kwargs = capture_root(actual)
    baseline_check = list(check_implementation(actual, baseline))
    del baseline
    result = {
        "experiment": "E1006b LAPACK root largest-CQR replacement screen",
        "source_sha256": observed,
        "baseline_checker": baseline_check,
        "root_shape": list(root.shape),
        "root_kwargs": root_kwargs,
        "screen": {},
        "selected": None,
        "parent_timing": None,
        "rotations": [],
        "decision": "NO_GO",
    }
    survivors = []
    for variant in VARIANTS:
        print("screen", variant, flush=True)
        if variant == "identity":
            stage_output = root
        elif variant == "normalize":
            stage_output = root.clone()
            stage_output = sub.normalize_columns_(stage_output)
        else:
            stage_output = invsqrt_cqr(
                root, variant, float(root_kwargs.get("ridge", 1.0e-5))
            )
        quality = stage_quality(root, stage_output)
        stage_ms = synchronized_ms(
            lambda variant=variant: (
                root
                if variant == "identity"
                else sub.normalize_columns_(root.clone())
                if variant == "normalize"
                else invsqrt_cqr(
                    root,
                    variant,
                    float(root_kwargs.get("ridge", 1.0e-5)),
                )
            )
        )
        output, fallback = call(actual, variant, audit=True)
        checker = list(check_implementation(actual, output))
        del output, stage_output
        row = {
            "stage_quality": quality,
            "single_stage_ms": stage_ms,
            "actual_checker": checker,
            "actual_fallback": fallback,
        }
        row["safe"] = bool(checker[0] and fallback["rows"] == 0)
        result["screen"][variant] = row
        if row["safe"]:
            survivors.append(variant)
        print(variant, row, flush=True)

    # Only time candidates whose isolated stage leaves at least 0.35 ms of
    # theoretical room against the measured 3.112-ms production CQR.
    eligible = [
        variant
        for variant in survivors
        if result["screen"][variant]["single_stage_ms"] <= 2.75
    ]
    if eligible:
        selected = min(
            eligible,
            key=lambda name: result["screen"][name]["single_stage_ms"],
        )
        result["selected"] = selected
        result["parent_timing"] = paired_parent(actual, selected, 24)
        timing = result["parent_timing"]
        print("parent", selected, timing, flush=True)
        safe = bool(
            timing["paired_saving_median_ms"] >= 0.35
            and timing["wins"] >= 18
            and not any(timing["candidate_fallback_rows"])
        )
        if safe:
            for rotation in ROTATIONS:
                data = matrix_for(rotation)
                output, fallback = call(data, selected, audit=True)
                checker = list(check_implementation(data, output))
                row = {
                    "rotation": rotation,
                    "checker": checker,
                    "fallback": fallback,
                    "passed": bool(checker[0] and fallback["rows"] == 0),
                }
                result["rotations"].append(row)
                print("rotation", row, flush=True)
                del data, output
                safe &= row["passed"]
                if not safe:
                    break
        if safe and len(result["rotations"]) == len(ROTATIONS):
            result["decision"] = "PROMOTE"

    result["source_sha256_at_finish"] = digest()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("decision", result["decision"], "output", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
