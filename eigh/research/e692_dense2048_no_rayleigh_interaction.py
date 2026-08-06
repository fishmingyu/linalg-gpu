"""Recheck dense2048 final-Rayleigh deletion after E690 integration."""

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


EXPECTED_HASH = "0517c9ba33252b7d3168caa327523dfbd351e91c1a4590362ac2bab493a7deb5"
EXPECTED_GPU_UUID = "98a64eff-8576-c204-4c2a-bd1ded23cc72"
DECLARED_SEED = 224466
ROTATIONS = (17, 5907, 99173, 20260703)
ORIGINAL_SPECTRAL = sub.spectral_split_eigh_2048
ORIGINAL_EIGH = torch.linalg.eigh


def source_hash() -> str:
    return hashlib.sha256((ROOT / "submission.py").read_bytes()).hexdigest()


def assert_environment() -> dict:
    observed = source_hash()
    if observed != EXPECTED_HASH:
        raise RuntimeError(f"source drift: expected {EXPECTED_HASH}, got {observed}")
    device = torch.cuda.current_device()
    properties = torch.cuda.get_device_properties(device)
    if str(properties.uuid) != EXPECTED_GPU_UUID:
        raise RuntimeError(f"wrong physical GPU: {properties.uuid}")
    current = int(torch.cuda.current_stream(device).cuda_stream)
    default = int(torch.cuda.default_stream(device).cuda_stream)
    if current != default:
        raise RuntimeError("default CUDA stream required")
    return {
        "logical_index": device,
        "name": properties.name,
        "uuid": str(properties.uuid),
        "current_stream": current,
        "default_stream": default,
    }


def matrix_for(rotation: int | None = None) -> torch.Tensor:
    declared = (
        DECLARED_SEED
        if rotation is None
        else _combine(DECLARED_SEED, rotation)
    )
    return generate_input(
        8, 2048, 1, benchmark_input_seed(declared), "dense"
    )


def solver_kwargs(rayleigh_values: bool) -> dict:
    def orthogonalize_large(matrix: torch.Tensor, **kwargs):
        rank = matrix.shape[-1]
        if rank == 1024:
            return sub.cholesky_orthonormalize(
                matrix, gram_precision="high", **kwargs
            )
        if rank == 512:
            return sub._e084_cholesky_orthonormalize512(
                matrix, gram_precision="high", **kwargs
            )
        return sub.cholesky_orthonormalize(matrix, **kwargs)

    return {
        "sign_iterations": 3,
        "range_iterations": 8,
        "reorthogonalize_every": 4,
        "lanczos_steps": 3,
        "split_levels": 2,
        "child_sign_iterations": 5,
        "child_range_iterations": 8,
        "child_lanczos_steps": 3,
        "child_boundary_width": 0,
        "boundary_width": 0,
        "newton_steps": 1,
        "rayleigh_values": rayleigh_values,
        "low_precision_sign": True,
        "asymmetric_high_iterations": 1,
        "asymmetric_direct_complement": False,
        "asymmetric_normalize_high": False,
        "orthogonalize_fn": orthogonalize_large,
        "leaf_solver": sub._e503_large_dense_recursive512_leaf,
    }


@contextmanager
def patched_no_rayleigh(enabled: bool):
    if enabled:
        def candidate(data, *args, **kwargs):
            kwargs["rayleigh_values"] = False
            return ORIGINAL_SPECTRAL(data, *args, **kwargs)

        sub.spectral_split_eigh_2048 = candidate
    try:
        yield
    finally:
        sub.spectral_split_eigh_2048 = ORIGINAL_SPECTRAL


def finite_output(output) -> bool:
    return bool(
        torch.isfinite(output[0]).all().item()
        and torch.isfinite(output[1]).all().item()
    )


@torch.no_grad()
def raw_audit(data: torch.Tensor, no_rayleigh: bool) -> dict:
    output = ORIGINAL_SPECTRAL(
        data, **solver_kwargs(not no_rayleigh)
    )
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
    }
    del output
    return result


def row_keys(matrix: torch.Tensor) -> list[tuple[float, float, float]]:
    keys = torch.stack(
        (matrix[:, 0, 0], matrix[:, 1, 1], matrix[:, 0, 1]), dim=1
    )
    return [tuple(float(value) for value in row) for row in keys.cpu().tolist()]


@torch.no_grad()
def guarded_audit(data: torch.Tensor, no_rayleigh: bool) -> dict:
    base_keys = row_keys(data)
    index_by_key = {key: index for index, key in enumerate(base_keys)}
    exact_keys: list[tuple[float, float, float]] = []
    calls = 0

    def eigh_wrapper(matrix: torch.Tensor, *args, **kwargs):
        nonlocal calls
        if matrix.ndim == 3 and matrix.shape[-2:] == (2048, 2048):
            calls += 1
            exact_keys.extend(row_keys(matrix))
        return ORIGINAL_EIGH(matrix, *args, **kwargs)

    with patched_no_rayleigh(no_rayleigh):
        torch.linalg.eigh = eigh_wrapper
        try:
            output = sub.custom_kernel(data)
        finally:
            torch.linalg.eigh = ORIGINAL_EIGH
    if any(key not in index_by_key for key in exact_keys):
        raise RuntimeError("unmapped fallback row")
    result = {
        "checker": check_implementation(data, output),
        "finite": finite_output(output),
        "full_n2048_eigh_calls": calls,
        "fallback_indices": sorted({index_by_key[key] for key in exact_keys}),
    }
    del output
    return result


@torch.no_grad()
def parent(data: torch.Tensor, no_rayleigh: bool):
    with patched_no_rayleigh(no_rayleigh):
        return sub.custom_kernel(data)


def elapsed(function) -> float:
    clear_l2_cache()
    begin = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    begin.record()
    output = function()
    end.record()
    end.synchronize()
    duration = float(begin.elapsed_time(end))
    del output
    return duration


def paired(data: torch.Tensor) -> dict:
    production = lambda: parent(data, False)
    candidate = lambda: parent(data, True)
    for function in (production, candidate, candidate, production):
        output = function()
        del output
    torch.cuda.synchronize()
    samples = {"production": [], "no_rayleigh": []}
    savings = []
    for pair in range(32):
        functions = (
            (("production", production), ("no_rayleigh", candidate))
            if pair % 2 == 0
            else (("no_rayleigh", candidate), ("production", production))
        )
        local = {}
        for name, function in functions:
            local[name] = elapsed(function)
            samples[name].append(local[name])
        savings.append(local["production"] - local["no_rayleigh"])
    return {
        "pairs": 32,
        "median_ms": {
            name: statistics.median(values) for name, values in samples.items()
        },
        "median_paired_saving_ms": statistics.median(savings),
        "candidate_wins": sum(value > 0.0 for value in savings),
        "samples_ms": samples,
        "paired_savings_ms": savings,
    }


@torch.no_grad()
def main() -> None:
    result = {
        "experiment": "dense2048 no-Rayleigh interaction after E690",
        "submission_sha256": EXPECTED_HASH,
        "environment": assert_environment(),
        "submission_modified": False,
        "cases": [],
    }
    actual = matrix_for()
    all_safe = True
    for rotation in (None, *ROTATIONS):
        data = actual if rotation is None else matrix_for(rotation)
        production = {
            "raw": raw_audit(data, False),
            "guarded": guarded_audit(data, False),
        }
        candidate = {
            "raw": raw_audit(data, True),
            "guarded": guarded_audit(data, True),
        }
        fallback_equal = bool(
            candidate["guarded"]["fallback_indices"]
            == production["guarded"]["fallback_indices"]
            and candidate["guarded"]["full_n2048_eigh_calls"]
            == production["guarded"]["full_n2048_eigh_calls"]
        )
        local_safe = bool(
            candidate["raw"]["checker"][0]
            and candidate["raw"]["finite"]
            and candidate["guarded"]["checker"][0]
            and candidate["guarded"]["finite"]
            and fallback_equal
        )
        row = {
            "label": "actual" if rotation is None else f"rotation_{rotation}",
            "production": production,
            "candidate": candidate,
            "fallback_mask_equal": fallback_equal,
            "safe": local_safe,
        }
        result["cases"].append(row)
        all_safe = all_safe and local_safe
        print(
            f"{row['label']} raw={candidate['raw']['checker'][0]} "
            f"guarded={candidate['guarded']['checker'][0]} "
            f"finite={candidate['raw']['finite'] and candidate['guarded']['finite']} "
            f"fallback_equal={fallback_equal} "
            f"fallback={candidate['guarded']['fallback_indices']}",
            flush=True,
        )
        if rotation is not None:
            del data

    result["parent32"] = paired(actual)
    timing = result["parent32"]
    result["gates"] = {
        "strict_finite_fallback_equal_actual_plus_4": all_safe,
        "parent_saving_at_least_0_15_ms": (
            timing["median_paired_saving_ms"] >= 0.15
        ),
        "candidate_wins_at_least_24_of_32": (
            timing["candidate_wins"] >= 24
        ),
    }
    result["decision"] = (
        "GO" if all(result["gates"].values()) else "NO_GO"
    )
    result["submission_sha256_at_finish"] = source_hash()
    if result["submission_sha256_at_finish"] != EXPECTED_HASH:
        raise RuntimeError("submission.py changed during experiment")
    path = ROOT / "results/e692_dense2048_no_rayleigh_interaction.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "decision": result["decision"],
        "parent_saving_ms": timing["median_paired_saving_ms"],
        "wins": timing["candidate_wins"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
