"""E943: replace dense1024's fixed [120,96,96] RR system EVD.

The experiment intercepts only the homogeneous benchmark's boundary
Rayleigh--Ritz solve and screens both existing owned n96 implementations.
Every other torch.linalg.eigh call remains untouched.  Promotion requires
rotated parent correctness and identical full-n1024 fallback behavior.
"""

from __future__ import annotations

from contextlib import contextmanager
from eval import _combine
import hashlib
import json
from pathlib import Path
import statistics
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import submission as sub
from reference import check_implementation, generate_input
from research.benchmark_inputs import benchmark_input_seed
from utils import clear_l2_cache


EXPECTED_HASH = "67e0bdeefdc720f910ae4371beddbc364d667a445deb4f4048957bf7eaf19d2c"
OUTPUT = ROOT / "results/e943_dense1024_owned_n96_rr_67e0bdee.json"
ORIGINAL_EIGH = torch.linalg.eigh
SOLVERS = {
    "small_n96": sub._small_n96_eigh,
    "rankdef_n96": sub._e204_rankdef_n96_eigh,
}
ROTATIONS = (
    None,
    1,
    2,
    3,
    17,
    42,
    123,
    999,
    1729,
    5907,
    65537,
    99173,
    314159,
    675891,
    20260703,
    8675309,
)


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = 75342 if rotation is None else _combine(75342, rotation)
    return generate_input(60, 1024, 2, benchmark_input_seed(declared), "dense")


@contextmanager
def patched(solver_name: str | None, capture: dict | None = None):
    calls = []
    solver = SOLVERS.get(solver_name)

    def wrapper(matrix, *args, **kwargs):
        shape = list(matrix.shape)
        calls.append(shape)
        if solver is not None and tuple(matrix.shape) == (120, 96, 96):
            if capture is not None and "matrix" not in capture:
                capture["matrix"] = matrix.detach().clone()
            vectors, values = solver(matrix)
            return values, vectors
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    torch.linalg.eigh = wrapper
    try:
        yield calls
    finally:
        torch.linalg.eigh = ORIGINAL_EIGH


@torch.no_grad()
def solve(data: torch.Tensor, solver_name: str | None, capture=None):
    with patched(solver_name, capture) as calls:
        output = sub.custom_kernel(data)
        torch.cuda.synchronize()
    return output, calls


@torch.no_grad()
def validate(data: torch.Tensor, solver_name: str | None) -> dict:
    output, calls = solve(data, solver_name)
    return {
        "checker": list(check_implementation(data, output)),
        "finite": bool(
            torch.isfinite(output[0]).all() and torch.isfinite(output[1]).all()
        ),
        "eigh_calls": calls,
        "large_fallbacks": [shape for shape in calls if shape[-1] >= 1024],
    }


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    value = float(begin.elapsed_time(end))
    del output
    return value


def paired(data: torch.Tensor, solver_name: str, pairs: int = 24) -> dict:
    functions = {
        "baseline": lambda: solve(data, None)[0],
        "candidate": lambda: solve(data, solver_name)[0],
    }
    for function in functions.values():
        function()
    samples = {name: [] for name in functions}
    savings = []
    names = tuple(functions)
    for index in range(pairs):
        order = names if not (index & 1) else tuple(reversed(names))
        row = {}
        for name in order:
            row[name] = elapsed(functions[name])
            samples[name].append(row[name])
        savings.append(row["baseline"] - row["candidate"])
    return {
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "samples_ms": samples,
        "paired_savings_ms": savings,
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "pairs": pairs,
    }


@torch.no_grad()
def main() -> None:
    digest = hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()
    if digest != EXPECTED_HASH:
        raise RuntimeError(f"source drift: {digest}")
    actual = matrix_for()
    capture = {}
    solve(actual, "small_n96", capture)
    local = capture["matrix"]
    torch_values, torch_vectors = ORIGINAL_EIGH(local)
    local_audit = {}
    for name, solver in SOLVERS.items():
        vectors, values = solver(local)
        torch.cuda.synchronize()
        scale = torch.linalg.matrix_norm(
            local.double(), ord=1, dim=(-2, -1)
        ).clamp_min(1.0e-30)
        residual = torch.linalg.matrix_norm(
            local.double() @ vectors.double()
            - vectors.double() * values.double()[:, None, :],
            ord=1,
            dim=(-2, -1),
        ) / scale
        eye = torch.eye(96, device=local.device, dtype=torch.float64)
        orthogonality = torch.linalg.matrix_norm(
            vectors.double().mT @ vectors.double() - eye,
            ord=1,
            dim=(-2, -1),
        )
        local_audit[name] = {
            "max_relative_residual": float(residual.max()),
            "max_orthogonality": float(orthogonality.max()),
            "max_value_delta": float((values - torch_values).abs().max()),
        }

    baseline_by_rotation = {}
    results = {}
    for solver_name in SOLVERS:
        rows = []
        all_safe = True
        for rotation in ROTATIONS:
            data = matrix_for(rotation)
            if rotation not in baseline_by_rotation:
                baseline_by_rotation[rotation] = validate(data, None)
            baseline = baseline_by_rotation[rotation]
            candidate = validate(data, solver_name)
            safe = bool(
                candidate["checker"][0]
                and candidate["finite"]
                and candidate["large_fallbacks"] == baseline["large_fallbacks"]
            )
            rows.append(
                {
                    "rotation": rotation,
                    "safe": safe,
                    "baseline": baseline,
                    "candidate": candidate,
                }
            )
            all_safe &= safe
            print(solver_name, rotation, safe, baseline, candidate, flush=True)
            if not safe:
                break
        timing = paired(actual, solver_name) if all_safe else None
        results[solver_name] = {
            "all_safe": all_safe,
            "rows": rows,
            "parent_timing": timing,
            "decision": (
                "PROMOTE"
                if timing
                and timing["median_paired_saving_ms"] >= 0.10
                and timing["candidate_wins"] >= 20
                else "NO_GO"
            ),
        }

    result = {
        "experiment": "E943 dense1024 owned n96 RR screen",
        "submission_sha256": digest,
        "local_audit": local_audit,
        "solvers": results,
    }
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
