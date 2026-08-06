"""E936: guard E934's projection deletion with 19 deterministic columns."""

from __future__ import annotations

from contextlib import contextmanager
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
from research.e934_n352_skip_projection_wide_rr import (
    candidate_solver,
    ORIGINAL_SOLVER,
)
from utils import clear_l2_cache


EXPECTED_HASH = "15afe4dadd11305f1b8de0279bc45fa83338b59159319a7d557ebf5049ebb14e"
FALLBACK_COUNTS: list[int] = []


@torch.no_grad()
def guarded_solver(data, *, lanczos_stats=None):
    vectors, values = candidate_solver(
        data, lanczos_stats=lanczos_stats, width=32
    )
    # Cross-subspace misses appear both around the 176 split and at the last
    # high-spectrum columns.  Nineteen fixed columns caught both historical
    # failures while remaining much cheaper than a full A@Q certificate.
    selected_vectors = torch.cat(
        (vectors[:, :, 168:185], vectors[:, :, -2:]), dim=2
    )
    selected_values = torch.cat(
        (values[:, 168:185], values[:, -2:]), dim=1
    )
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    residual = (
        data @ selected_vectors
        - selected_vectors * selected_values[:, None, :]
    )
    torch.set_float32_matmul_precision(previous)
    score = residual.abs().sum(dim=1).amax(dim=1) / values.abs().amax(
        dim=1
    ).clamp_min(1.0e-20)
    risk = score > 5.5e-2
    count = int(risk.sum().item())
    FALLBACK_COUNTS.append(count)
    if count:
        safe_vectors, safe_values = ORIGINAL_SOLVER(data[risk].contiguous())
        vectors[risk] = safe_vectors
        values[risk] = safe_values
    return vectors, values


@contextmanager
def patched(candidate: bool):
    sub._e202_small_n352_eigh = guarded_solver if candidate else ORIGINAL_SOLVER
    try:
        yield
    finally:
        sub._e202_small_n352_eigh = ORIGINAL_SOLVER


def parent(data, candidate):
    with patched(candidate):
        return sub.custom_kernel(data)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def fuzz_specs():
    specs = []
    for rotation in range(64):
        specs.append((40, 1, _combine(123456, 1009 * rotation + 17), rotation))
    for cond in (0, 2, 4):
        for rotation in range(12):
            specs.append(
                (40, cond, _combine(123456 + cond, 7919 * rotation + 31), rotation)
            )
    for batch in (1, 7, 19, 63):
        for rotation in range(4):
            specs.append(
                (batch, 1, _combine(123456 + batch, 3571 * rotation + 47), rotation)
            )
    return specs


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    rows = []
    for index, (batch, cond, declared, rotation) in enumerate(fuzz_specs()):
        data = generate_input(
            batch, 352, cond, benchmark_input_seed(declared), "dense"
        )
        before = len(FALLBACK_COUNTS)
        output = parent(data, True)
        torch.cuda.synchronize()
        check = list(check_implementation(data, output))
        fallback = FALLBACK_COUNTS[-1] if len(FALLBACK_COUNTS) > before else None
        rows.append(
            {
                "index": index,
                "batch": batch,
                "cond": cond,
                "rotation": rotation,
                "declared_seed": declared,
                "fallback_count": fallback,
                "checker": check,
            }
        )
        if not check[0]:
            break

    actual = generate_input(
        40, 352, 1, benchmark_input_seed(123456), "dense"
    )
    parent(actual, False)
    parent(actual, True)
    torch.cuda.synchronize()
    baseline, candidate, savings = [], [], []
    FALLBACK_COUNTS.clear()
    for pair in range(24):
        order = (False, True) if pair % 2 == 0 else (True, False)
        local = {}
        for enabled in order:
            label = "candidate" if enabled else "baseline"
            local[label] = elapsed(lambda e=enabled: parent(actual, e))
            (candidate if enabled else baseline).append(local[label])
        savings.append(local["baseline"] - local["candidate"])
    result = {
        "experiment": "E936 guarded n352 second-projection deletion",
        "submission_sha256": digest,
        "fuzz": {
            "requested": len(fuzz_specs()),
            "completed": len(rows),
            "all_pass": len(rows) == len(fuzz_specs()) and all(
                row["checker"][0] for row in rows
            ),
            "rows": rows,
        },
        "timing": {
            "baseline_median_ms": statistics.median(baseline),
            "candidate_median_ms": statistics.median(candidate),
            "median_paired_saving_ms": statistics.median(savings),
            "candidate_wins": sum(value > 0 for value in savings),
            "actual_fallback_counts": FALLBACK_COUNTS,
            "baseline_samples_ms": baseline,
            "candidate_samples_ms": candidate,
            "paired_savings_ms": savings,
        },
    }
    path = ROOT / f"results/e936_n352_guarded_projection_delete_{digest[:8]}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
