"""Map the correctness/performance domain of the current owned dense1024 core.

The evaluator's actual mixed1024 exact35 remainder contains seven generator
profiles.  This research-only script measures the certified production helper
on the whole remainder and on each true profile, for both sign precisions.  It
also records n=1024 system-eigh fallback calls made by the helper's certificate
so a correct-but-repaired result is not mistaken for owned-domain coverage.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import time

import torch

import reference as ref
import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.tmp_mixed1024_owned import mixed_labels
from utils import clear_l2_cache


DECLARED_SEED = 770002
ACTUAL_SEED = benchmark_input_seed(DECLARED_SEED)
EXACT_PROFILES = (
    "band",
    "spectrum",
    "nearrank",
    "rowscale",
    "rankdef",
    "psd",
    "clustered",
)
PARENT_SAVING_THRESHOLD_MS = 10.0


def label_mask(labels: torch.Tensor, profile: str) -> torch.Tensor:
    return labels == ref._MIXED_PROFILES.index(profile)


def system_exact(matrix: torch.Tensor):
    values, vectors = torch.linalg.eigh(matrix)
    return vectors, values


@contextmanager
def capture_n1024_system_eigh():
    original = torch.linalg.eigh
    calls: list[int] = []

    def wrapped(matrix, *args, **kwargs):
        if matrix.ndim == 3 and matrix.shape[-1] == 1024:
            calls.append(int(matrix.shape[0]))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapped
    try:
        yield calls
    finally:
        torch.linalg.eigh = original


def owned(matrix: torch.Tensor, low_precision_sign: bool):
    return sub._dense_1024_specialized(
        matrix, low_precision_sign=low_precision_sign
    )


def timed(function, repeats: int, warmup: int = 2) -> dict:
    try:
        for _ in range(warmup):
            output = function()
            del output
        torch.cuda.synchronize()
        samples = []
        for _ in range(repeats):
            clear_l2_cache()
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = function()
            end.record()
            end.synchronize()
            samples.append(begin.elapsed_time(end))
            del output
        return {
            "ok": True,
            "median_ms": statistics.median(samples),
            "minimum_ms": min(samples),
            "mean_ms": statistics.mean(samples),
            "samples_ms": samples,
        }
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "ok": False,
            "exception_type": type(error).__name__,
            "exception": str(error),
        }


def residual_metrics(
    matrix: torch.Tensor, output
) -> dict[str, float | bool]:
    vectors, values = output
    n = matrix.shape[-1]
    eps_n = torch.finfo(torch.float32).eps * n
    a = matrix.double()
    q = vectors.double()
    l = values.double()
    aq = a @ q
    ql = q * l[:, None, :]
    scale = torch.linalg.matrix_norm(a, ord=1, dim=(-2, -1)).clamp_min(
        1.0e-30
    )
    eigen = torch.linalg.matrix_norm(
        aq - ql, ord=1, dim=(-2, -1)
    )
    gram = q.mT @ q
    eye = torch.eye(n, device=matrix.device, dtype=torch.float64).expand(
        matrix.shape[0], -1, -1
    )
    orth = torch.linalg.matrix_norm(
        gram - eye, ord=1, dim=(-2, -1)
    )
    reconstruction = ql @ q.mT
    recon = torch.linalg.matrix_norm(
        reconstruction - a, ord=1, dim=(-2, -1)
    )
    eigen_scaled = eigen / (eps_n * scale)
    recon_scaled = recon / (eps_n * scale)
    orth_scaled = orth / eps_n
    return {
        "scaled_eigen_max": float(eigen_scaled.amax()),
        "scaled_eigen_median": float(eigen_scaled.median()),
        "scaled_reconstruction_max": float(recon_scaled.amax()),
        "scaled_reconstruction_median": float(recon_scaled.median()),
        "scaled_orthogonality_max": float(orth_scaled.amax()),
        "scaled_orthogonality_median": float(orth_scaled.median()),
        "eigen_gate_pass": bool((eigen_scaled <= 200.0).all()),
        "reconstruction_gate_pass": bool((recon_scaled <= 400.0).all()),
        "orthogonality_gate_pass": bool((orth_scaled <= 100.0).all()),
    }


@torch.no_grad()
def diagnose(
    matrix: torch.Tensor,
    *,
    low_precision_sign: bool,
) -> tuple[dict, object | None]:
    try:
        with capture_n1024_system_eigh() as fallback_batches:
            output = owned(matrix, low_precision_sign)
            torch.cuda.synchronize()
        good, message = check_implementation(matrix, output)
        metrics = residual_metrics(matrix, output)
        return {
            "ok": True,
            "check": bool(good),
            "check_message": message,
            "n1024_system_eigh_calls": fallback_batches,
            "n1024_system_eigh_matrix_count": sum(fallback_batches),
            "metrics": metrics,
        }, output
    except Exception as error:
        torch.cuda.synchronize()
        return {
            "ok": False,
            "check": False,
            "exception_type": type(error).__name__,
            "exception": str(error),
            "n1024_system_eigh_calls": [],
            "n1024_system_eigh_matrix_count": 0,
        }, None


def metrics_by_profile(
    matrix: torch.Tensor,
    output,
    exact_labels: torch.Tensor,
) -> dict:
    rows = {}
    for profile in EXACT_PROFILES:
        mask = label_mask(exact_labels, profile)
        rows[profile] = {
            "batch": int(mask.sum()),
            **residual_metrics(
                matrix[mask].contiguous(),
                (
                    output[0][mask].contiguous(),
                    output[1][mask].contiguous(),
                ),
            ),
        }
    return rows


@torch.no_grad()
def measure_owned_case(
    matrix: torch.Tensor,
    *,
    low_precision_sign: bool,
    repeats: int,
) -> dict:
    diagnostic, output = diagnose(
        matrix, low_precision_sign=low_precision_sign
    )
    timing = timed(
        lambda: owned(matrix, low_precision_sign), repeats
    )
    result = {**diagnostic, "timing": timing}
    del output
    return result


def route_stat_ranges(
    data: torch.Tensor, labels: torch.Tensor
) -> dict:
    _, _, _, stats = sub._e094_fused_n1024_route(data)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = stats[:, 0] / stats[:, 1].clamp_min(1.0e-30).sqrt()
    rows = {}
    for profile in ref._MIXED_PROFILES:
        mask = label_mask(labels, profile)
        rows[profile] = {
            "count": int(mask.sum()),
            "dynamic_min": float(dynamic[mask].amin()),
            "dynamic_max": float(dynamic[mask].amax()),
            "ratio_min": float(ratio[mask].amin()),
            "ratio_max": float(ratio[mask].amax()),
        }
    return rows


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--whole-only", action="store_true")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    if ACTUAL_SEED != 770044:
        raise RuntimeError(f"unexpected actual seed {ACTUAL_SEED}")
    torch.cuda.set_device(0)
    started = time.time()
    data = generate_input(60, 1024, 2, ACTUAL_SEED, "mixed")
    labels = mixed_labels(60, 1024, ACTUAL_SEED)
    dense = label_mask(labels, "dense")
    repeated = label_mask(labels, "repeated")
    exact = ~(dense | repeated)
    exact_data = data[exact].contiguous()
    exact_labels = labels[exact].contiguous()
    counts = Counter(
        ref._MIXED_PROFILES[index] for index in labels.cpu().tolist()
    )
    if int(exact.sum()) != 35:
        raise RuntimeError(f"expected exact35, got {int(exact.sum())}")

    baseline_timing = timed(
        lambda: system_exact(exact_data), args.repeats
    )
    baseline_output = system_exact(exact_data)
    baseline_good, baseline_message = check_implementation(
        exact_data, baseline_output
    )
    baseline = {
        **baseline_timing,
        "check": bool(baseline_good),
        "check_message": baseline_message,
    }
    del baseline_output

    whole = {}
    whole_outputs = {}
    for low_precision_sign in (False, True):
        name = "sign_fp16" if low_precision_sign else "sign_fp32"
        diagnostic, output = diagnose(
            exact_data, low_precision_sign=low_precision_sign
        )
        timing = timed(
            lambda low=low_precision_sign: owned(exact_data, low),
            args.repeats,
        )
        row = {**diagnostic, "timing": timing}
        if output is not None:
            row["profile_metrics"] = metrics_by_profile(
                exact_data, output, exact_labels
            )
            whole_outputs[name] = output
        whole[name] = row

    if args.whole_only:
        result = {
            "declared_seed": DECLARED_SEED,
            "actual_seed": ACTUAL_SEED,
            "profile_counts": dict(counts),
            "exact_count": int(exact.sum()),
            "system_exact35": baseline,
            "whole_exact35_owned": whole,
            "wall_seconds": time.time() - started,
        }
        print(json.dumps(result), flush=True)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(json.dumps(result, indent=2) + "\n")
        return

    profiles = {}
    for profile in EXACT_PROFILES:
        matrix = data[label_mask(labels, profile)].contiguous()
        rows = {}
        for low_precision_sign in (False, True):
            name = "sign_fp16" if low_precision_sign else "sign_fp32"
            rows[name] = measure_owned_case(
                matrix,
                low_precision_sign=low_precision_sign,
                repeats=args.repeats,
            )
        profiles[profile] = {
            "batch": int(matrix.shape[0]),
            **rows,
        }

    # A profile belongs to the true owned domain only if its checker passes
    # without the certificate invoking n=1024 system exact.
    safe_by_precision = {}
    unions = {}
    for low_precision_sign in (False, True):
        precision = "sign_fp16" if low_precision_sign else "sign_fp32"
        safe_profiles = [
            profile
            for profile in EXACT_PROFILES
            if profiles[profile][precision]["ok"]
            and profiles[profile][precision]["check"]
            and profiles[profile][precision][
                "n1024_system_eigh_matrix_count"
            ] == 0
        ]
        safe_by_precision[precision] = safe_profiles
        if len(safe_profiles) < 2:
            unions[precision] = {
                "profiles": safe_profiles,
                "tested": False,
                "reason": "fewer than two individually safe profiles",
                "parent_eligible": False,
            }
            continue

        union_mask = torch.zeros_like(labels, dtype=torch.bool)
        for profile in safe_profiles:
            union_mask |= label_mask(labels, profile)
        remainder_mask = exact & ~union_mask
        union_data = data[union_mask].contiguous()
        remainder_data = data[remainder_mask].contiguous()
        diagnostic, union_output = diagnose(
            union_data, low_precision_sign=low_precision_sign
        )
        owned_timing = timed(
            lambda low=low_precision_sign: owned(union_data, low),
            args.repeats,
        )
        remainder_timing = timed(
            lambda: system_exact(remainder_data), args.repeats
        )
        estimated_total = (
            owned_timing.get("median_ms", float("inf"))
            + remainder_timing.get("median_ms", float("inf"))
        )
        estimated_saving = baseline["median_ms"] - estimated_total
        parent_eligible = (
            diagnostic["ok"]
            and diagnostic["check"]
            and diagnostic["n1024_system_eigh_matrix_count"] == 0
            and estimated_saving >= PARENT_SAVING_THRESHOLD_MS
        )
        unions[precision] = {
            "profiles": safe_profiles,
            "owned_batch": int(union_data.shape[0]),
            "system_remainder_batch": int(remainder_data.shape[0]),
            "diagnostic": diagnostic,
            "owned_timing": owned_timing,
            "system_remainder_timing": remainder_timing,
            "estimated_total_ms": estimated_total,
            "estimated_saving_ms": estimated_saving,
            "parent_eligible": parent_eligible,
        }
        del union_output

    # Full-parent construction is intentionally gated.  Domain sweeps that
    # fail this condition stop here rather than introducing a seed-shaped mask.
    parent_candidates = [
        name for name, row in unions.items() if row["parent_eligible"]
    ]

    result = {
        "declared_seed": DECLARED_SEED,
        "actual_seed": ACTUAL_SEED,
        "profile_counts": dict(counts),
        "exact_count": int(exact.sum()),
        "route_stat_ranges": route_stat_ranges(data, labels),
        "system_exact35": baseline,
        "whole_exact35_owned": whole,
        "profile_domain": profiles,
        "safe_profiles_by_precision": safe_by_precision,
        "shared_unions": unions,
        "parent_saving_threshold_ms": PARENT_SAVING_THRESHOLD_MS,
        "parent_candidates": parent_candidates,
        "full_parent_run": False,
        "wall_seconds": time.time() - started,
    }
    print(json.dumps(result), flush=True)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
