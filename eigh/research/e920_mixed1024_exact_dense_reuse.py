"""E920: test current dense1024 recursive asset on mixed1024's exact subgroup."""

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
from utils import clear_l2_cache


EXPECTED_HASH = "fbf457500c805c75d9ad6251e1573bb9b10470935c976fe034e3a6f507d75c39"
ROTATIONS = (None, 17, 5907, 99173, 20260703, 271828, 314159)


def data_for(rotation=None):
    declared = 770002 if rotation is None else _combine(770002, rotation)
    return generate_input(
        60, 1024, 2, benchmark_input_seed(declared), "mixed"
    )


def masks(data):
    _, repeated, _, stats = sub._e094_fused_n1024_route(data)
    trace = stats[:, 0]
    frobenius2 = stats[:, 1].clamp_min(1.0e-30)
    dynamic = stats[:, 3] / stats[:, 2].clamp_min(1.0e-30)
    ratio = trace / frobenius2.sqrt()
    dense = (dynamic > 1.0e3) & (dynamic < 1.0e6) & (ratio.abs() < 0.5)
    clustered = (dynamic < 1.01) & (ratio > 1.0) & ~repeated
    repeated = repeated & ~(dense | clustered)
    exact = ~(dense | repeated | clustered)
    return exact, stats


@contextmanager
def count_eigh():
    original = torch.linalg.eigh
    calls = []

    def wrapped(matrix, *args, **kwargs):
        calls.append(list(matrix.shape))
        return original(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapped
    try:
        yield calls
    finally:
        torch.linalg.eigh = original


def dense_candidate(matrix, scale, *, aggressive):
    kwargs = {
        "low_precision_sign": aggressive,
        "matrix_scale": scale,
    }
    if aggressive:
        kwargs.update(
            leaf_eigh_fn=sub._e507_dense1024_leaf_eigh_skip_newton,
            child_complete_qr=True,
        )
    return sub._dense_1024_specialized(matrix, **kwargs)


def elapsed(function):
    clear_l2_cache()
    begin, end = torch.cuda.Event(True), torch.cuda.Event(True)
    begin.record(); output = function(); end.record(); end.synchronize()
    value = float(begin.elapsed_time(end)); del output
    return value


@torch.no_grad()
def main():
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    results = {}
    for rotation in ROTATIONS:
        data = data_for(rotation)
        exact, stats = masks(data)
        local = data[exact].contiguous()
        scale = stats[exact, 4].contiguous()
        native = sub._e549_native_band32_mask(local)
        row = {
            "exact_count": int(local.shape[0]),
            "native_count": int(native.sum()),
        }
        for aggressive in (True, False):
            name = "dense_aggressive" if aggressive else "dense_conservative"
            try:
                with count_eigh() as calls:
                    output = dense_candidate(
                        local, scale, aggressive=aggressive
                    )
                    torch.cuda.synchronize()
                row[name] = {
                    "checker": list(check_implementation(local, output)),
                    "eigh_calls": calls,
                }
            except (torch.linalg.LinAlgError, RuntimeError) as error:
                row[name] = {"error": str(error)}
            print(rotation, name, row[name], flush=True)
        results[str(rotation)] = row

    data = data_for()
    exact, stats = masks(data)
    local = data[exact].contiguous()
    scale = stats[exact, 4].contiguous()
    functions = {
        "owned_exact": lambda: sub._e549_owned_exact1024(local),
        "dense_aggressive": lambda: dense_candidate(local, scale, aggressive=True),
        "dense_conservative": lambda: dense_candidate(local, scale, aggressive=False),
    }
    timing = {}
    for name, function in functions.items():
        function(); torch.cuda.synchronize()
        samples = [elapsed(function) for _ in range(9)]
        timing[name] = {
            "median_ms": statistics.median(samples),
            "samples_ms": samples,
        }
        print(name, timing[name], flush=True)
    result = {
        "experiment": "E920 mixed1024 exact subgroup dense-route reuse",
        "submission_sha256": digest,
        "rotations": results,
        "timing": timing,
    }
    path = ROOT / "results/e920_mixed1024_exact_dense_reuse_fbf45750.json"
    path.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
