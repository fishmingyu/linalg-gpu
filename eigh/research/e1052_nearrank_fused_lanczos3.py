"""E1052: specialize the fused two-probe Lanczos3 asset for n768/n384."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import math
from pathlib import Path
import statistics

import torch

import submission as sub
from eval import _combine
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "b1bc100a606d91077d401d75dec39551aca871209749af3c177108306623f2b0"
OUTPUT = ROOT / "results/e1052_nearrank_fused_lanczos3_b1bc100a.json"
ORIGINAL_STATS = sub.stochastic_lanczos_stats


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def specialized_source(n: int, cluster: int, threads: int, warps: int, name: str):
    source = sub._E940_N1024_LANCZOS3_SOURCE
    replacements = (
        (sub._E940_N1024_LANCZOS3_NAME, name),
        ("__cluster_dims__(4, 1, 1)", f"__cluster_dims__({cluster}, 1, 1)"),
        ("__launch_bounds__(256, 1)", f"__launch_bounds__({threads}, 1)"),
        ("constexpr int N = 1024;", f"constexpr int N = {n};"),
        ("constexpr int CLUSTER = 4;", f"constexpr int CLUSTER = {cluster};"),
        ("constexpr int WARPS = 8;", f"constexpr int WARPS = {warps};"),
        ("0.03125f", f"{1.0 / math.sqrt(n):.16g}f"),
    )
    for old, new in replacements:
        if old not in source:
            raise RuntimeError(f"missing source anchor {old!r}")
        source = source.replace(old, new)
    return source


ROOT_NAME = "e1052_n768_cluster3_fused_two_probe_lanczos3"
CHILD_NAME = "e1052_n384_cluster2_fused_two_probe_lanczos3"
ROOT_KERNEL = sub.CUDAKernel(
    sub._fast_nvrtc_compile(
        specialized_source(768, 3, 256, 8, ROOT_NAME), ROOT_NAME
    ),
    ROOT_NAME,
)
CHILD_KERNEL = sub.CUDAKernel(
    sub._fast_nvrtc_compile(
        specialized_source(384, 2, 192, 6, CHILD_NAME), CHILD_NAME
    ),
    CHILD_NAME,
)


@torch.no_grad()
def fused_stats(matrix, *, steps=32, probes=8):
    if steps != 3 or probes != 2 or matrix.shape[-1] not in (384, 768):
        return ORIGINAL_STATS(matrix, steps=steps, probes=probes)
    batch = matrix.shape[0]
    median = torch.empty((batch,), device=matrix.device)
    lower = torch.empty_like(median)
    upper = torch.empty_like(median)
    if matrix.shape[-1] == 768:
        ROOT_KERNEL.launch(
            (batch * 3, 1, 1),
            (256, 1, 1),
            (matrix, median, lower, upper),
        )
    else:
        CHILD_KERNEL.launch(
            (batch * 2, 1, 1),
            (192, 1, 1),
            (matrix, median, lower, upper),
        )
    return median, lower, upper


@contextmanager
def patched(enabled):
    sub.stochastic_lanczos_stats = fused_stats if enabled else ORIGINAL_STATS
    try:
        yield
    finally:
        sub.stochastic_lanczos_stats = ORIGINAL_STATS


def parent(data, enabled):
    with patched(enabled):
        return sub.custom_kernel(data)


def elapsed(fn):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = fn()
    end.record()
    end.synchronize()
    del output
    return float(begin.elapsed_time(end))


def paired(data, repeats=24):
    for enabled in (False, True, True, False):
        value = parent(data, enabled)
        del value
    rows = []
    for index in range(repeats):
        order = (False, True) if not index & 1 else (True, False)
        row = {}
        for enabled in order:
            row["candidate" if enabled else "base"] = elapsed(
                lambda e=enabled: parent(data, e)
            )
        rows.append(row)
    savings = [row["base"] - row["candidate"] for row in rows]
    return {
        "base_median_ms": statistics.median(row["base"] for row in rows),
        "candidate_median_ms": statistics.median(row["candidate"] for row in rows),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "repeats": repeats,
        "rows": rows,
    }


def matrix_for(rotation=None):
    declared = 770005 if rotation is None else _combine(770005, rotation)
    return generate_input(
        60, 1024, 0, benchmark_input_seed(declared), "nearrank"
    )


@torch.no_grad()
def capture_lanczos_inputs(data):
    captured = []

    def capture(matrix, *, steps=32, probes=8):
        if steps == 3 and probes == 2 and matrix.shape[-1] in (384, 768):
            captured.append(matrix.detach())
        return ORIGINAL_STATS(matrix, steps=steps, probes=probes)

    sub.stochastic_lanczos_stats = capture
    try:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    finally:
        sub.stochastic_lanczos_stats = ORIGINAL_STATS
    return captured, output


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(f"source drift: {digest()}")
    actual = matrix_for()
    captured, baseline_output = capture_lanczos_inputs(actual)
    if [matrix.shape[-1] for matrix in captured] != [768, 384]:
        raise RuntimeError(f"unexpected captured shapes {[x.shape for x in captured]}")
    stat_differences = []
    for matrix in captured:
        old = ORIGINAL_STATS(matrix, steps=3, probes=2)
        new = fused_stats(matrix, steps=3, probes=2)
        stat_differences.append({
            "shape": list(matrix.shape),
            "median_max_abs": float((old[0] - new[0]).abs().amax()),
            "lower_max_abs": float((old[1] - new[1]).abs().amax()),
            "upper_max_abs": float((old[2] - new[2]).abs().amax()),
        })
    candidate_output = parent(actual, True)
    checks = [{
        "rotation": None,
        "checker": list(check_implementation(actual, candidate_output)),
        "q_max_abs_vs_base": float(
            (baseline_output[0] - candidate_output[0]).abs().amax()
        ),
        "l_max_abs_vs_base": float(
            (baseline_output[1] - candidate_output[1]).abs().amax()
        ),
    }]
    timing = paired(actual) if checks[0]["checker"][0] else None
    if timing is not None and timing["paired_saving_median_ms"] > 0.10:
        for rotation in (17, 5907, 99173, 20260703, 3, 42, 123, 1729):
            data = matrix_for(rotation)
            output = parent(data, True)
            row = {
                "rotation": rotation,
                "checker": list(check_implementation(data, output)),
            }
            checks.append(row)
            print(row, flush=True)
            if not row["checker"][0]:
                break
    result = {
        "experiment": "E1052 nearrank fused n768/n384 Lanczos3",
        "submission_sha256": EXPECTED,
        "default_queue_only": True,
        "stat_differences": stat_differences,
        "checks": checks,
        "timing": timing,
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
