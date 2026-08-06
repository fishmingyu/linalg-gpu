"""E1066: reduce the PDL producer grid with wider L10 row panels."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import statistics

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from research.e1065_cqr512_l10_y0_pdl import cqr_candidate
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "3e216664bd27f3109e14bbc0d2aec2879be2702a13054fcb4ec5cefb781e93a9"
OUTPUT = ROOT / "results/e1066_cqr512_pdl_producer_rows.json"
ORIGINAL = sub._e084_cholesky_orthonormalize512


def digest():
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def elapsed(function):
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


def paired(old, new, pairs=24):
    old(); new(); new(); old(); torch.cuda.synchronize()
    samples = []
    for index in range(pairs):
        order = (("old", old), ("new", new))
        if index & 1:
            order = tuple(reversed(order))
        row = {}
        for name, function in order:
            row[name] = elapsed(function)
        samples.append(row)
    savings = [row["old"] - row["new"] for row in samples]
    return {
        "old_median_ms": statistics.median(row["old"] for row in samples),
        "new_median_ms": statistics.median(row["new"] for row in samples),
        "paired_saving_median_ms": statistics.median(savings),
        "wins": sum(value > 0 for value in savings),
        "rows": samples,
    }


@contextmanager
def patched(rows):
    if rows is None:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL
    else:
        def candidate(value, **kwargs):
            return cqr_candidate(value, producer_rows=rows, **kwargs)
        sub._e084_cholesky_orthonormalize512 = candidate
    try:
        yield
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL


@torch.no_grad()
def main():
    if digest() != EXPECTED:
        raise RuntimeError(digest())
    data = generate_input(60, 1024, 2, benchmark_input_seed(75342), "dense")
    captured = None
    kwargs = None

    def capture(value, **local_kwargs):
        nonlocal captured, kwargs
        if captured is None:
            captured = value.detach().clone(); kwargs = dict(local_kwargs)
        return ORIGINAL(value, **local_kwargs)

    sub._e084_cholesky_orthonormalize512 = capture
    try:
        output = sub.custom_kernel(data)
    finally:
        sub._e084_cholesky_orthonormalize512 = ORIGINAL
    baseline_checker = list(check_implementation(data, output)); del output
    reference = ORIGINAL(captured, **kwargs)
    screens = {}
    for rows in (32, 64, 128):
        candidate = cqr_candidate(captured, producer_rows=rows, **kwargs)
        screens[str(rows)] = {
            "max_abs": float((reference - candidate).abs().amax()),
            "bitwise_equal": bool(torch.equal(reference, candidate)),
            "stage": paired(
                lambda: ORIGINAL(captured, **kwargs),
                lambda rows=rows: cqr_candidate(
                    captured, producer_rows=rows, **kwargs
                ),
            ),
        }
        print(rows, screens[str(rows)], flush=True)
    best = max(
        (32, 64, 128),
        key=lambda rows: screens[str(rows)]["stage"]["paired_saving_median_ms"],
    )

    def parent(rows):
        with patched(rows):
            return sub.custom_kernel(data)

    candidate_parent = parent(best)
    result = {
        "experiment": "E1066 CQR512 PDL L10 producer row-panel sweep",
        "submission_sha256": EXPECTED,
        "baseline_checker": baseline_checker,
        "screens": screens,
        "best_rows": best,
        "parent_checker": list(check_implementation(data, candidate_parent)),
        "parent": paired(lambda: parent(None), lambda: parent(best)),
        "submission_sha256_at_finish": digest(),
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
