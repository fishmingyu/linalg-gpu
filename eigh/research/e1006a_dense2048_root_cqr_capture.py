"""E1006a: capture and characterize all dense2048 root CQR checkpoints.

The two low checkpoints are the two explicit iterations of the root power
range loop; the high checkpoint is the route-owned minimax helper.  Call-order
instrumentation is used only to observe the frozen source.  Candidate routing
is implemented separately with explicit checkpoint ownership.

Default CUDA queue, synchronized wall clock, no streams/events.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from pathlib import Path
import statistics
import time

import torch

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


ROOT = Path(__file__).resolve().parents[1]
EXPECTED = "5d7b5c0698ef0ed831518e29058cf14369293850a88557edab051f22ebc1f20f"
OUTPUT = ROOT / "results/e1006a_dense2048_root_cqr_capture_5d7b5c06.json"
ORIGINAL_CQR = sub.cholesky_orthonormalize
ORIGINAL_HIGH = sub._dense2048_minimax4_orthonormalize
ORIGINAL_EIGH = torch.linalg.eigh


def digest() -> str:
    return hashlib.sha256(Path(sub.__file__).read_bytes()).hexdigest()


def matrix_for() -> torch.Tensor:
    return generate_input(
        8, 2048, 1, benchmark_input_seed(224466), "dense"
    )


@contextlib.contextmanager
def capture(captured: dict):
    low_index = 0

    def cqr(value: torch.Tensor, **kwargs):
        nonlocal low_index
        if value.shape[-2:] == (2048, 1024):
            label = f"root_low_{low_index}"
            low_index += 1
            captured[label] = {
                "value": value.detach().clone(),
                "kwargs": dict(kwargs),
            }
        return ORIGINAL_CQR(value, **kwargs)

    def high(value: torch.Tensor):
        if value.shape[-2:] != (2048, 1024):
            raise RuntimeError(f"unexpected high shape {value.shape}")
        captured["root_high"] = {
            "value": value.detach().clone(),
            "kwargs": {},
        }
        return ORIGINAL_HIGH(value)

    sub.cholesky_orthonormalize = cqr
    sub._dense2048_minimax4_orthonormalize = high
    try:
        yield
    finally:
        sub.cholesky_orthonormalize = ORIGINAL_CQR
        sub._dense2048_minimax4_orthonormalize = ORIGINAL_HIGH


@torch.no_grad()
def spectrum(value: torch.Tensor) -> dict:
    source = value.to(torch.float64)
    gram = source.mT @ source
    eigenvalues = torch.linalg.eigvalsh(gram)
    diagonal_mean = gram.diagonal(dim1=-2, dim2=-1).mean(dim=-1)
    smallest = eigenvalues[:, 0]
    largest = eigenvalues[:, -1]
    ratio = largest / diagonal_mean
    return {
        "lambda_min_min": float(smallest.min()),
        "lambda_min_median": float(smallest.median()),
        "lambda_max_max": float(largest.max()),
        "lambda_max_median": float(largest.median()),
        "lambda_max_over_diag_mean_max": float(ratio.max()),
        "lambda_max_over_diag_mean_median": float(ratio.median()),
        "condition_max": float((largest / smallest).max()),
        "condition_median": float((largest / smallest).median()),
    }


def synchronized_ms(fn) -> float:
    clear_l2_cache()
    torch.cuda.synchronize()
    begin = time.perf_counter_ns()
    output = fn()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter_ns() - begin) / 1.0e6
    del output
    return elapsed


def stage_timing(value: torch.Tensor, label: str, kwargs: dict) -> dict:
    if label == "root_high":
        fn = lambda: ORIGINAL_HIGH(value)
    else:
        fn = lambda: ORIGINAL_CQR(value, **kwargs)
    for _ in range(4):
        output = fn()
        del output
    torch.cuda.synchronize()
    samples = [synchronized_ms(fn) for _ in range(16)]
    return {
        "samples_ms": samples,
        "median_ms": statistics.median(samples),
        "best_ms": min(samples),
    }


@torch.no_grad()
def main() -> None:
    observed = digest()
    if observed != EXPECTED:
        raise RuntimeError(f"submission source drift: {observed}")
    data = matrix_for()
    exact = {"calls": 0, "rows": 0}

    def eigh(value, *args, **kwargs):
        if value.ndim == 3 and value.shape[-2:] == (2048, 2048):
            exact["calls"] += 1
            exact["rows"] += int(value.shape[0])
        return ORIGINAL_EIGH(value, *args, **kwargs)

    captured = {}
    torch.linalg.eigh = eigh
    try:
        with capture(captured):
            output = sub.custom_kernel(data)
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH
    expected = {"root_low_0", "root_low_1", "root_high"}
    if set(captured) != expected:
        raise RuntimeError(f"captured {sorted(captured)}, expected {sorted(expected)}")
    result = {
        "experiment": "E1006a dense2048 root CQR capture",
        "source_sha256": observed,
        "default_queue_only": True,
        "route_ownership": {
            "root_low_0": "root power-range loop checkpoint 0",
            "root_low_1": "root power-range loop checkpoint 1",
            "root_high": "root asymmetric high checkpoint helper",
            "production_dispatch_requirement": (
                "explicit loop checkpoint/callsite parameter; never global call count"
            ),
        },
        "parent": {
            "checker": list(check_implementation(data, output)),
            "exact_n2048": exact,
        },
        "checkpoints": {},
    }
    del output, data
    for label in ("root_low_0", "root_low_1", "root_high"):
        item = captured.pop(label)
        value, kwargs = item["value"], item["kwargs"]
        print("checkpoint", label, kwargs, flush=True)
        result["checkpoints"][label] = {
            "shape": list(value.shape),
            "kwargs": {
                key: val
                for key, val in kwargs.items()
                if isinstance(val, (str, int, float, bool))
            },
            "spectrum": spectrum(value),
            "production_timing": stage_timing(value, label, kwargs),
        }
        print(label, result["checkpoints"][label], flush=True)
        del value
        torch.cuda.empty_cache()
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print("output", OUTPUT, flush=True)


if __name__ == "__main__":
    main()
